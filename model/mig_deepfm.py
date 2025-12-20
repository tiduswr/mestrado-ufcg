import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import sqlite3
from collections import defaultdict

from recbole.model.context_aware_recommender import DeepFM
from recbole.utils import InputType

# Import da camada MIG
from model.mig_layer import ATTRIBUTE_VECTOR_SIZE, MIGLayer

# Configurações Globais
DB_PATH = "../freelancers.db" 
OLD_WORKER_THRESHOLD = 20
TOP_K_SIMILAR = 5

class MIGDeepFM(DeepFM):
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super(MIGDeepFM, self).__init__(config, dataset)

        # 1. Configurações de Campos
        self.user_field = config['USER_ID_FIELD']
        self.item_field = config['ITEM_ID_FIELD']
        # Campo que sinaliza Cold Start
        self.is_cold_field = 'is_cold_start'
        
        # Descobre o número máximo de usuários conhecidos (para proteção em produção)
        # O RecBole armazena isso no dataset.field2token_id ou num_embeddings
        # Vamos tentar pegar o limite da tabela de embeddings de token
        if hasattr(self.token_embedding_table, 'num_embeddings'):
             self.max_token_limit = self.token_embedding_table.num_embeddings
        else:
             # Fallback caso seja ModuleList
             self.max_token_limit = 0 

        # 2. Inicializa o módulo MIG
        self.mig_layer = MIGLayer(self.embedding_size, ATTRIBUTE_VECTOR_SIZE).to(self.device)

        # 3. Mapa de Similaridade
        self.user_similarity_map = self._load_similarity_map(dataset)

    def _load_similarity_map(self, dataset):
        """Eq. [cite_start]3 e 4 do Artigo MIG: Similaridade via Co-bidding [cite: 123-132]"""
        print("🔌 Tentando carregar mapa de similaridade MIG...")
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='project_bids';")
            if cursor.fetchone() is None:
                print("⚠️ Tabela 'project_bids' não encontrada. MIG usará fallback.")
                conn.close()
                return {}
            query = "SELECT bidder_id, project_id FROM project_bids"
            df = pd.read_sql_query(query, conn)
            conn.close()
        except Exception as e:
            print(f"⚠️ Erro ao carregar banco ({e}). MIG usará fallback.")
            return {}

        bid_counts = df['bidder_id'].value_counts()
        old_worker_ids = set(bid_counts[bid_counts >= OLD_WORKER_THRESHOLD].index)
        project_popularity = df['project_id'].value_counts().to_dict()

        project_to_old_workers = defaultdict(list)
        df_old = df[df['bidder_id'].isin(old_worker_ids)]
        for pid, group in df_old.groupby('project_id'):
            project_to_old_workers[pid] = group['bidder_id'].values

        token_map = dataset.field2token_id[self.user_field]
        similarity_map = {}
        worker_projects = df.groupby('bidder_id')['project_id'].apply(list).to_dict()

        count = 0
        for real_uid, projects_bid_on in worker_projects.items():
            if str(real_uid) not in token_map: continue
            token_uid = token_map[str(real_uid)]
            if real_uid in old_worker_ids: continue 

            candidate_scores = defaultdict(float)
            for pid in projects_bid_on:
                if pid in project_to_old_workers:
                    weight = 1.0 / np.log(1 + project_popularity[pid])
                    for old_uid in project_to_old_workers[pid]:
                        candidate_scores[old_uid] += weight

            if not candidate_scores: continue
            top_k = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K_SIMILAR]
            total_score = sum(s for _, s in top_k) + 1e-9 

            final_indices, final_weights = [], []
            for old_uid, score in top_k:
                if str(old_uid) in token_map:
                    final_indices.append(token_map[str(old_uid)])
                    final_weights.append(score / total_score)

            if final_indices:
                similarity_map[token_uid] = (
                    torch.tensor(final_indices, dtype=torch.long), 
                    torch.tensor(final_weights, dtype=torch.float)
                )
                count += 1
        print(f"✅ Mapa MIG gerado para {count} usuários.")
        return similarity_map

    def get_initial_embedding(self, cold_user_ids):
        """
        Gera v_init. Recebe IDs já "seguros" (Clamped).
        """
        batch_size = cold_user_ids.size(0)
        v_init = torch.zeros(batch_size, self.embedding_size, device=self.device)
        cold_list = cold_user_ids.cpu().tolist()

        for i, uid_token in enumerate(cold_list):
            if uid_token in self.user_similarity_map:
                indices, weights = self.user_similarity_map[uid_token]
                indices = indices.to(self.device)
                weights = weights.to(self.device)
                embedding = self._get_feature_embedding(self.user_field, indices)
                v_init[i] = torch.sum(embedding * weights.unsqueeze(1), dim=0)
            else:
                # Fallback: Se for usuário novo REAL (ID 0) ou simulado sem vizinhos
                # Pega o embedding do próprio ID (que será o ID 0 se for novo)
                single_emb = self._get_feature_embedding(self.user_field, torch.tensor([uid_token], device=self.device))
                v_init[i] = single_emb.squeeze(0)

        return v_init

    # ========================================================================
    # HELPERS
    # ========================================================================
    
    def _get_feature_embedding(self, field_name, indices):
        if field_name in self.token_field_names:
            idx = self.token_field_names.index(field_name)
            table = self.token_embedding_table
            if hasattr(table, 'offsets'):
                offset = table.offsets[idx]
                return table.embedding(indices + offset)
            else:
                return table[idx](indices)
        
        if field_name in self.float_field_names:
            idx = self.float_field_names.index(field_name)
            float_val = indices.unsqueeze(1).float()
            if hasattr(self, 'float_embedding_table') and len(self.float_embedding_table) > idx:
                return self.float_embedding_table[idx](float_val)
            return float_val.expand(-1, self.embedding_size)
            
        return torch.zeros(len(indices), self.embedding_size, device=self.device)

    def _get_seq_embedding(self, field_name, interaction, indices):
        if field_name in self.token_seq_field_names:
            idx = self.token_seq_field_names.index(field_name)
            table = self.token_seq_embedding_table[idx]
            seq_data = interaction[field_name][indices]
            emb = table(seq_data)
            
            possible_len_fields = [f"{field_name}_len", "user_skills_len"]
            lengths = None
            for lf in possible_len_fields:
                if lf in interaction:
                    lengths = interaction[lf][indices]
                    break
            if lengths is None:
                lengths = torch.sum(seq_data != 0, dim=1)
            return emb, lengths
        return None, None

    # ========================================================================
    # FORWARD PASS (COM PROTEÇÃO PARA NOVOS USUÁRIOS)
    # ========================================================================

    def forward(self, interaction):
        # 1. PROTEÇÃO DE IDs (SAFE CLAMP)
        # Se vier um ID maior que o limite da tabela (Usuário Novo em Produção),
        # transformamos em 0 (Unknown) para não dar erro de índice.
        # O MIG vai corrigir o embedding desse usuário depois.
        
        if self.max_token_limit > 0:
            # Pega referência dos IDs originais
            raw_user_ids = interaction[self.user_field]
            
            # Se encontrar IDs fora do limite, substitui por 0
            if (raw_user_ids >= self.max_token_limit).any():
                # Precisamos clonar para não alterar o dataset original
                safe_user_ids = raw_user_ids.clone()
                safe_user_ids[safe_user_ids >= self.max_token_limit] = 0
                
                # Cria uma interação temporária com IDs seguros
                interaction_safe = interaction.clone()
                interaction_safe.interaction[self.user_field] = safe_user_ids
            else:
                interaction_safe = interaction
                safe_user_ids = raw_user_ids
        else:
            interaction_safe = interaction
            safe_user_ids = interaction[self.user_field]

        # 2. Embeddings Base (Usando IDs Seguros)
        deepfm_all_embeddings = self.concat_embed_input_fields(interaction_safe)

        # 3. Verifica Flag Cold Start
        if self.is_cold_field in interaction:
            is_cold = interaction[self.is_cold_field].bool()
        else:
            is_cold = torch.zeros(interaction.length, dtype=torch.bool, device=self.device)

        # 4. Lógica MIG
        if is_cold.any():
            cold_indices = torch.where(is_cold)[0]
            # Usa os safe_user_ids (que podem ser 0) para o gerador inicial
            cold_user_ids = safe_user_ids[cold_indices]

            # A. Initial Generator (Pega embedding do ID 0 ou média de vizinhos)
            v_init = self.get_initial_embedding(cold_user_ids)

            # B. Features Estáticas
            static_fields = ['country', 'hourlyrate', 'reputation']
            attr_embeddings_list = []
            for field in static_fields:
                if field in interaction:
                    data = interaction[field][cold_indices]
                    emb = self._get_feature_embedding(field, data)
                    attr_embeddings_list.append(emb)
                else:
                    attr_embeddings_list.append(torch.zeros(len(cold_indices), self.embedding_size, device=self.device))

            attribute_vector = torch.cat(attr_embeddings_list, dim=-1)

            # C. Histórico (Skills)
            history_emb, seq_lengths = self._get_seq_embedding('user_skills', interaction, cold_indices)

            # D. Refinamento
            if history_emb is not None:
                v_warm = self.mig_layer(v_init, attribute_vector, history_emb, seq_lengths)
            else:
                v_warm = v_init 

            # E. Injeção: Substitui o embedding do ID 0 pelo embedding gerado
            user_field_idx = -1
            if self.user_field in self.token_field_names:
                user_field_idx = self.token_field_names.index(self.user_field)
            
            if user_field_idx != -1:
                deepfm_all_embeddings[cold_indices, user_field_idx, :] = v_warm

        # 5. DeepFM Logics
        y_fm = self.first_order_linear(interaction_safe) + self.fm(deepfm_all_embeddings)

        batch_size = deepfm_all_embeddings.shape[0]
        deepfm_all_embeddings = deepfm_all_embeddings.view(batch_size, -1)
        
        y_deep = self.mlp_layers(deepfm_all_embeddings)
        y_deep = self.deep_predict_layer(y_deep)

        y = self.sigmoid(y_fm + y_deep)
        
        # 6. Correção DDP (Dummy Gradient)
        if self.training:
            dummy_term = 0.0
            for param in self.mig_layer.parameters():
                dummy_term = dummy_term + param.sum()
            y = y + dummy_term * 0.0

        return y.squeeze(-1)