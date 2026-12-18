# Copyright (c) 2026-present Naver Cloud Corp.
# This source code is based on code from the Segment Anything Model (SAM)
# (https://github.com/facebookresearch/segment-anything).

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
from typing import List, Tuple, Type, Optional

from ..common.transformer import TwoWayTransformer
from ..common.modules import LayerNorm2d, MLP, PositionEmbeddingRandom


class Decoder(nn.Module):
    def __init__(
        self,
        image_size: int = 1024,
        encoder_embed_size: int = 64,
        decoder_embed_dim: int = 256,
        num_multimask_outputs: int = 3,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
        activation: Type[nn.Module] = nn.GELU,
        deep_mask_prompt: int = 0,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        tranformer architecture.

        Arguments:
          image_size (int): the spatial
          encoder_embed_size (int): the channel dimension of image embedding
          decoder_embed_dim (int): the channel dimension of the decoder
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
          activation (nn.Module): the type of activation to use when
            upscaling masks
        """
        super().__init__()
        self.decoder_embed_dim = decoder_embed_dim
        self.image_size = (image_size, image_size)
        self.encoder_embed_size = (encoder_embed_size, encoder_embed_size)

        # prompt encoder
        self.prompt_encoder = PromptEncoder(
            embed_dim=self.decoder_embed_dim,
            image_embedding_size=self.encoder_embed_size,
            input_image_size=self.image_size,
            deep_mask_prompt=deep_mask_prompt,
        )

        # mask decoder
        self.mask_decoder = SAMMaskDecoder(
            decoder_embed_dim=self.decoder_embed_dim,
            num_multimask_outputs=num_multimask_outputs,
            activation=activation,
            iou_head_depth=iou_head_depth,
            iou_head_hidden_dim=iou_head_hidden_dim,
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        input_masks: Optional[torch.Tensor],
        attack_tokens=None,
        attack_embeds=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          points (tuple(torch.Tensor, torch.Tensor) or none): point coordinates
            and labels to embed.
          boxes (torch.Tensor or none): boxes to embed
          masks (torch.Tensor or none): masks to embed
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """

        sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(
            points=points, boxes=boxes, input_masks=input_masks,
        )

        image_pe = self.prompt_encoder.get_dense_pe()

        masks, iou_pred, upscaled_embedding = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            attack_tokens=attack_tokens,
            attack_embeds=attack_embeds,
            return_upscaled_embedding=True,
        )

        out_dict = {
            "iou_predictions": iou_pred,
            "masks": [masks],
            "upscaled_embedding": upscaled_embedding,
        }
        return out_dict


class SAMDecoder(Decoder):
    def __init__(
        self,
        image_size: int = 1024,
        encoder_embed_size: int = 64,
        decoder_embed_dim: int = 256,
        num_multimask_outputs: int = 3,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
        activation: Type[nn.Module] = nn.GELU,
        deep_mask_prompt: int = 0,
    ) -> None:
        super().__init__(image_size, encoder_embed_size, decoder_embed_dim,
                         num_multimask_outputs, iou_head_depth, iou_head_hidden_dim,
                         activation, deep_mask_prompt,
                        )

        # prompt encoder
        self.prompt_encoder = SAMPromptEncoder(
            embed_dim=self.decoder_embed_dim,
            image_embedding_size=self.encoder_embed_size,
            input_image_size=self.image_size,
            deep_mask_prompt=deep_mask_prompt,
        )


class PromptEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        image_embedding_size: Tuple[int, int],
        input_image_size: Tuple[int, int],
        deep_mask_prompt: int = 0,
    ) -> None:
        """
        Encodes prompts for input to SAM's mask decoder.

        Arguments:
          embed_dim (int): The prompts' embedding dimension
          image_embedding_size (tuple(int, int)): The spatial size of the
            image embedding, as (H, W).
          input_image_size (int): The padded size of the image as input
            to the image encoder, as (H, W).
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings: int = 4  # pos/neg point + 2 box corners
        point_embeddings = [
            nn.Embedding(1, embed_dim) for i in range(self.num_point_embeddings)
        ]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        self.no_mask_embed = nn.Embedding(1, embed_dim)
        
        # required in onnx-converting
        mask_in_chans = 256
        self.mask_downscaling = nn.Sequential(
           nn.Conv2d(1, mask_in_chans // 8, kernel_size=2, stride=2),
           LayerNorm2d(mask_in_chans // 8),
           nn.GELU(),
           nn.Conv2d(mask_in_chans // 8, mask_in_chans // 4, kernel_size=2, stride=2),
           LayerNorm2d(mask_in_chans // 4),
           nn.GELU(),
           nn.Conv2d(mask_in_chans // 4, mask_in_chans // 2, kernel_size=2, stride=2),
           LayerNorm2d(mask_in_chans // 2),
           nn.GELU(),
           nn.Conv2d(mask_in_chans // 2, mask_in_chans, kernel_size=2, stride=2),
           LayerNorm2d(mask_in_chans),
           nn.GELU(),
           nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        
        self.mlps = None
        if deep_mask_prompt > 0:
            self.mlps = MLP(embed_dim, embed_dim, embed_dim, deep_mask_prompt)

    def get_dense_pe(self) -> torch.Tensor:
        """
        Returns the positional encoding used to encode point prompts,
        applied to a dense set of points the shape of the image encoding.

        Returns:
          torch.Tensor: Positional encoding with shape
            1x(embed_dim)x(embedding_h)x(embedding_w)
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(
        self, points: torch.Tensor, labels: torch.Tensor, pad: bool
    ) -> torch.Tensor:
        """Embeds point prompts."""
        points = points + 0.5  # Shift to center of pixel
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), device=points.device)
            padding_label = -torch.ones((labels.shape[0], 1), device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)
        point_embedding = self.pe_layer.forward_with_coords(
            points, self.input_image_size
        )

        point_embedding[labels == -1] = 0.0
        point_embedding[labels == -1] += self.not_a_point_embed.weight
        point_embedding[labels == 0] += self.point_embeddings[0].weight
        point_embedding[labels == 1] += self.point_embeddings[1].weight

        return point_embedding

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """Embeds box prompts."""
        boxes = boxes[:, :4]
        
        boxes = boxes + 0.5  # Shift to center of pixel
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(
            coords, self.input_image_size
        )
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Embeds mask inputs."""
        mask_embedding = self.mask_downscaling(masks.unsqueeze(1))
        
        if self.mlps is not None:
            b, c, h, w = mask_embedding.shape
            mask_embedding = mask_embedding.permute(0, 2, 3, 1).view(b, h*w, c)
            mask_embedding = self.mlps(mask_embedding).view(b, h, w, c).permute(0, 3, 1, 2)
            
        return mask_embedding

    def _get_batch_size(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        masks: Optional[torch.Tensor],
    ) -> int:
        """
        Gets the batch size of the output given the batch size of the input prompts.
        """
        if points is not None:
            return points[0].shape[0]
        elif boxes is not None:
            return boxes.shape[0]
        elif masks is not None:
            return masks.shape[0]
        else:
            return 1

    def _get_device(self) -> torch.device:
        return self.point_embeddings[0].weight.device

    def forward(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        input_masks: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Embeds different types of prompts, returning both sparse and dense
        embeddings.

        Arguments:
          points (tuple(torch.Tensor, torch.Tensor) or none): point coordinates
            and labels to embed.
          boxes (torch.Tensor or none): boxes to embed
          masks (torch.Tensor or none): masks to embed

        Returns:
          torch.Tensor: sparse embeddings for the points and boxes, with shape
            BxNx(embed_dim), where N is determined by the number of input points
            and boxes.
          torch.Tensor: dense embeddings for the masks, in the shape
            Bx(embed_dim)x(embed_H)x(embed_W)
        """
        bs = self._get_batch_size(points, boxes, input_masks)
        sparse_embeddings = torch.empty(
            (bs, 0, self.embed_dim), device=self._get_device()
        )
        if points is not None:
            coords, labels = points
            point_embeddings = self._embed_points(coords, labels, pad=boxes is None)
            sparse_embeddings = torch.cat([sparse_embeddings, point_embeddings], dim=1)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings], dim=1)

        if input_masks is None:
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, self.image_embedding_size[0], self.image_embedding_size[1]
            )
        else:
            dense_embeddings = self._embed_masks(input_masks)
            
        return sparse_embeddings, dense_embeddings


class SAMPromptEncoder(PromptEncoder):
    def __init__(
        self,
        embed_dim: int,
        image_embedding_size: Tuple[int, int],
        input_image_size: Tuple[int, int],
        activation: Type[nn.Module] = nn.GELU,
        deep_mask_prompt: int = 0,
    ) -> None:
        super().__init__(embed_dim, image_embedding_size,
                         input_image_size, deep_mask_prompt
                        )
        mask_in_chans=16
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Embeds mask inputs."""
        if masks.dim() == 3:
            masks = masks.unsqueeze(1)

        if masks.shape[2:] == (1024, 1024):
            masks = nn.functional.interpolate(
                masks, (self.image_embedding_size[0]*4, self.image_embedding_size[1]*4),
                mode="bilinear", align_corners=False
            )
        mask_embedding = self.mask_downscaling(masks)

        if self.mlps is not None:
            b, c, h, w = mask_embedding.shape
            mask_embedding = mask_embedding.permute(0, 2, 3, 1).view(b, h*w, c)
            mask_embedding = self.mlps(mask_embedding).view(b, h, w, c).permute(0, 3, 1, 2)

        return mask_embedding


class SAMMaskDecoder(nn.Module):
    def __init__(
        self,
        decoder_embed_dim: int,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        tranformer architecture.

        Arguments:
          decoder_embed_dim (int): the channel dimension of the transformer
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.decoder_embed_dim = decoder_embed_dim
        self.num_multimask_outputs = num_multimask_outputs

        self.iou_token = nn.Embedding(1, decoder_embed_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, decoder_embed_dim)

        self.transformer = TwoWayTransformer(
            depth=2, embedding_dim=decoder_embed_dim, mlp_dim=2048, num_heads=8
        )

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(
                decoder_embed_dim, decoder_embed_dim // 4, kernel_size=2, stride=2
            ),
            LayerNorm2d(decoder_embed_dim // 4),
            activation(),
            nn.ConvTranspose2d(
                decoder_embed_dim // 4, decoder_embed_dim // 8, kernel_size=2, stride=2
            ),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(decoder_embed_dim, decoder_embed_dim, decoder_embed_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

        self.iou_prediction_head = MLP(
            decoder_embed_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        attack_tokens=None,
        attack_embeds=None,
        return_upscaled_embedding=False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        # Concatenate output tokens
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight], dim=0
        )
        output_tokens = output_tokens.unsqueeze(0).expand(
            sparse_prompt_embeddings.size(0), -1, -1
        )
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        if attack_tokens is not None:
            attack_tokens = attack_tokens.unsqueeze(0).expand(
                sparse_prompt_embeddings.size(0), -1, -1
            )
            tokens = torch.cat((tokens, attack_tokens), dim=1)
            
        if attack_embeds is not None:
            image_embeddings = image_embeddings + attack_embeds
            
        # Expand per-image data in batch direction to be per-mask
        repeat_count = torch.tensor([tokens.shape[0]], device=image_embeddings.device)
        src = torch.repeat_interleave(image_embeddings, repeat_count, dim=0)
        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, repeat_count, dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for index, mlp in enumerate(self.output_hypernetworks_mlps):
            hyper_in_list.append(mlp(mask_tokens_out[:, index, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)

        if return_upscaled_embedding:
            return masks, iou_pred, upscaled_embedding
        return masks, iou_pred
