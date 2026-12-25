"""
matbert_branch.py
-----------------
MatBERT 文本编码分支（本地模型加载）。

功能：
1. 从本地路径加载 MatBERT 模型和 tokenizer
2. 接收 tokenized 文本输入，编码取 [CLS] 特征
3. 投影至统一维度 D_f

依赖：
    pip install transformers
    模型权重：matBert/matbert-base-uncased/（本地目录）
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
from transformers import BertModel, AutoTokenizer


class MatBERTBranch(nn.Module):
    """
    MatBERT 文本编码分支。

    参数
    ----
    model_name  : 本地模型目录路径 或 HuggingFace 模型标识符
    output_dim  : 输出投影维度（对应 D_f）
    max_length  : 最大 token 数（BERT 上限 512）
    dropout     : Dropout 概率
    """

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
        """Phase 1：冻结所有 BERT 参数"""
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_top_layers(self, n: int = 4):
        """
        Phase 2：解冻 BERT 顶部 n 层（Transformer 编码器最后 n 层）

        参数
        ----
        n : 解冻层数（从最后一层往前数）
        """
        total_layers = len(self.bert.encoder.layer)
        for i, layer in enumerate(self.bert.encoder.layer):
            if i >= (total_layers - n):
                for param in layer.parameters():
                    param.requires_grad = True

    def unfreeze_all(self):
        """Phase 3：解冻所有 BERT 参数"""
        for param in self.bert.parameters():
            param.requires_grad = True


    def tokenize(self, texts: list[str], device: torch.device) -> dict:
        """对文本列表进行 tokenize，返回张量字典"""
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
        """
        输入
        ----
        input_ids       : (B, L) tokenized 输入
        attention_mask  : (B, L) 注意力掩码
        return_sequence : 是否额外返回 token 级投影序列

        输出
        ----
        F_text : (B, output_dim) 文本特征向量（[CLS] 投影）
        seq    : (B, L, output_dim) token 级投影，仅当 return_sequence=True

        为什么需要 token 序列
        --------------------
        融合若只拿 [CLS] 单向量，跨注意力的序列长度为 1，softmax 恒等于 1，
        注意力退化为线性映射（W_q / W_k 梯度恒为零）。保留 token 序列后
        softmax 才真正在多个 key 上竞争，模型得以挑出 "atop"/"hollow" 等
        位型词。CatBERT 文本仅约 14 词，这部分额外开销可忽略。
        """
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