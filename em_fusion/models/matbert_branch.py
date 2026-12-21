
from __future__ import annotations

import os
import torch
import torch.nn as nn
from transformers import BertModel, AutoTokenizer


class MatBERTBranch(nn.Module):

    MODEL_DIM = 768

    def __init__(
        self,
        model_name: str = "matBert/matbert-base-uncased",
        output_dim: int = 256,
        max_length: int = 256,
        dropout: float = 0.1,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.max_length = max_length
        self.output_dim = output_dim

        model_path = model_name
        if not os.path.isabs(model_path):
            candidates = [
                model_path,
                os.path.join("d:/Users/HP/Desktop/muti", model_path),
            ]
            for cand in candidates:
                if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "config.json")):
                    model_path = cand
                    break

        print(f"[MatBERTBranch] 加载模型：{model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        from transformers import BertConfig
        config = BertConfig.from_pretrained(model_path, add_pooling_layer=False)
        self.bert = BertModel(config)
        if load_pretrained:
            bin_path = os.path.join(model_path, "pytorch_model.bin")
            if os.path.exists(bin_path):
                state_dict = torch.load(bin_path, map_location="cpu", weights_only=False)
                self.bert.load_state_dict(state_dict, strict=False)
            else:
                self.bert = BertModel.from_pretrained(model_path, add_pooling_layer=False)
            self.freeze_all()
        else:
            print("[MatBERTBranch] 不加载预训练权重，BERT 随机初始化并全程可训练")
            self.unfreeze_all()

        self.projection = nn.Sequential(
            nn.Linear(self.MODEL_DIM, self.MODEL_DIM // 2),
            nn.LayerNorm(self.MODEL_DIM // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.MODEL_DIM // 2, output_dim),
            nn.LayerNorm(output_dim),
        )


    def freeze_all(self):
        for param in self.bert.parameters():
            param.requires_grad = False
        print("[MatBERTBranch] BERT 全部参数已冻结")

    def unfreeze_top_layers(self, n: int = 4):
        total_layers = len(self.bert.encoder.layer)
        for i, layer in enumerate(self.bert.encoder.layer):
            if i >= (total_layers - n):
                for param in layer.parameters():
                    param.requires_grad = True
        print(f"[MatBERTBranch] 已解冻 BERT 后 {n} 层（共 {total_layers} 层）")

    def unfreeze_all(self):
        for param in self.bert.parameters():
            param.requires_grad = True
        print("[MatBERTBranch] BERT 全部参数已解冻")


    def tokenize(self, texts: list[str], device: torch.device) -> dict:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in encoded.items()}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        return_sequence: bool = False,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=False,
        )
        hidden = outputs.last_hidden_state
        F_text = self.projection(hidden[:, 0, :])

        if return_sequence:
            return F_text, self.projection(hidden)
        return F_text
