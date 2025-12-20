import torch
import torch.nn as nn
import torch.nn.functional as F

# $3 x 64 = 192.
ATTRIBUTE_VECTOR_SIZE = 192

class MIGLayer(nn.Module):
    def __init__(self, embedding_size, attribute_vector_size):
        super(MIGLayer, self).__init__()
        self.embedding_size = embedding_size

        # 1. Meta Competence Adaptor (Mantido - Eq. 6)
        # Recebe atributos -> Gera lambda (escala)
        self.competence_mlp = nn.Sequential(
            nn.Linear(attribute_vector_size, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_size),
            nn.Sigmoid() 
        )
        
        # 2. Meta Interest Adaptor (Versão ORIGINAL: Attention - Eq. 8 e 9)
        # No artigo: X_att = Softmax(Q * K^T / sqrt(d)) * X
        # Onde Q e K são projeções do histórico X.
        
        # Projeções Lineares para Query e Key
        self.W_Q = nn.Linear(embedding_size, embedding_size)
        self.W_K = nn.Linear(embedding_size, embedding_size)
        # O histórico X atua como Value (V) diretamente, conforme Eq. 8
        
        # MLP final para gerar o Beta (Shift) a partir do histórico ponderado
        self.interest_mlp = nn.Sequential(
            nn.Linear(embedding_size, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_size)
        )

    def forward(self, v_init, attribute_vector, history_sequence, sequence_lengths):
        """
        Args:
            v_init: (Batch, Emb)
            attribute_vector: (Batch, Attr_Dim)
            history_sequence: (Batch, Seq_Len, Emb) - Histórico de lances (X_i)
            sequence_lengths: (Batch) - Tamanho real de cada sequência (para máscara)
        """
        
        # --- A. Competence Adaptation (Eq. 7) ---
        # v_warm = lambda * v_init
        lambda_val = self.competence_mlp(attribute_vector)
        v_warm_competence = lambda_val * v_init
        
        # --- B. Interest Adaptation (Self-Attention) ---
        
        # 1. Calcular Q e K (Eq. 167) [cite: 167]
        # Q = X * W_Q, K = X * W_K
        Q = self.W_Q(history_sequence) # (Batch, Seq, Emb)
        K = self.W_K(history_sequence) # (Batch, Seq, Emb)
        
        # 2. Scaled Dot-Product (Eq. 164)
        # Scores = (Q * K^T) / sqrt(d)
        # Batch matrix multiplication: (B, Seq, Emb) x (B, Emb, Seq) -> (B, Seq, Seq)
        attention_scores = torch.bmm(Q, K.transpose(1, 2))
        attention_scores = attention_scores / (self.embedding_size ** 0.5)
        
        # 3. Mascaramento (Padding Mask)
        # É CRUCIAL ignorar os zeros do padding, senão a atenção foca neles.
        mask = self._get_padding_mask(sequence_lengths, history_sequence.size(1), device=history_sequence.device)
        # Define score muito baixo (-inf) onde é padding para o Softmax dar 0
        attention_scores = attention_scores.masked_fill(mask.unsqueeze(1), -1e9)

        # 4. Softmax e Aplicação no Value (X)
        attention_weights = F.softmax(attention_scores, dim=-1) # (B, Seq, Seq)
        
        # X_att = Weights * X_i (Eq. 8)
        X_att = torch.bmm(attention_weights, history_sequence) # (B, Seq, Emb)
        
        # 5. Pooling (Aggregation)
        # O artigo diz que X_att entra no MLP (Eq. 9). Como X_att é uma sequência,
        # e beta é um vetor, precisamos agregar. 
        # A prática comum em Self-Attention para classificação/embedding é Mean Pooling ou Sum Pooling.
        # Vamos usar Mean Pooling considerando apenas os itens válidos.
        
        # Cria máscara booleana para zerar padding novamente antes da média
        # mask shape: (Batch, Seq) -> True onde é padding
        valid_mask = ~mask
        valid_mask = valid_mask.unsqueeze(-1).float() # (Batch, Seq, 1)
        
        # Soma apenas os válidos
        sum_embeddings = torch.sum(X_att * valid_mask, dim=1)
        # Divide pelo tamanho real da sequência (evita divisão por zero com clamp)
        lengths_expanded = sequence_lengths.unsqueeze(1).clamp(min=1).float()
        pooled_interest = sum_embeddings / lengths_expanded # (Batch, Emb)
        
        # 6. Gerar Beta (Shift) (Eq. 9)
        beta_val = self.interest_mlp(pooled_interest)
        
        # --- C. Combinação Final (Eq. 10) ---
        # v_warm = lambda * v_init + beta
        v_warm = v_warm_competence + beta_val
        
        return v_warm

    def _get_padding_mask(self, lengths, max_len, device):
        """Gera máscara: True onde é padding (deve ser ignorado)."""
        # range: [0, 1, ..., max_len-1]
        range_tensor = torch.arange(max_len, device=device).unsqueeze(0) # (1, max_len)
        # lengths: [5, 2, ...] -> (B, 1)
        # mask: True se indice >= length
        mask = range_tensor >= lengths.unsqueeze(1)
        return mask