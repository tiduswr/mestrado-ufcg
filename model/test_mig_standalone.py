import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import shutil
import os
import sqlite3
from collections import defaultdict

from mig_layer import MIGLayer

# ==========================================
# 1. TESTE DA CAMADA MIG (Neural Network)
# ==========================================
def test_mig_layer_shapes():
    print("--- Testando MIGLayer (GRU + MLPs) ---")
    
    # Configurações Fake
    BATCH_SIZE = 4
    EMB_SIZE = 16
    ATTR_SIZE = 32 # Ex: country(10) + rep(1) + etc...
    SEQ_LEN = 5
    
    # Instancia a camada
    model = MIGLayer(embedding_size=EMB_SIZE, attribute_vector_size=ATTR_SIZE)
    
    # Cria Tensors Aleatórios (Inputs Fakes)
    v_init = torch.randn(BATCH_SIZE, EMB_SIZE)
    attr_vector = torch.randn(BATCH_SIZE, ATTR_SIZE)
    
    # Histórico (Batch, Seq, Emb)
    history_seq = torch.randn(BATCH_SIZE, SEQ_LEN, EMB_SIZE)
    
    # Lengths (tamanhos reais das sequências)
    # User 0: 5 itens, User 1: 3 itens, User 2: 1 item, User 3: 0 itens (caso extremo)
    seq_lengths = torch.tensor([5, 3, 1, 1], dtype=torch.long) 
    # Nota: User 3 com len 1 para evitar crash na GRU se sua implementação não tratar 0.
    # Se tratar 0, teste com 0.
    
    # Forward Pass
    try:
        output = model(v_init, attr_vector, history_seq, seq_lengths)
        
        # Verificações
        assert output.shape == (BATCH_SIZE, EMB_SIZE), f"Shape errado! Esperado {(BATCH_SIZE, EMB_SIZE)}, recebido {output.shape}"
        assert not torch.isnan(output).any(), "A saída contém NaNs!"
        
        print("✅ MIGLayer Forward Pass: SUCESSO. Shape de saída correto.")
        
    except Exception as e:
        print(f"❌ Erro no MIGLayer: {e}")
        raise e

# ==========================================
# 2. TESTE DA LÓGICA DE SIMILARIDADE (SQL)
# ==========================================
def test_similarity_logic():
    print("\n--- Testando Lógica de Similaridade (SQL & Math) ---")
    
    # Criar um banco SQLite temporário em memória para o teste
    db_path = "test_temp.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Criar tabela fake
    cursor.execute("CREATE TABLE project_bids (bidder_id INTEGER, project_id INTEGER)")
    
    # Inserir dados Mockados
    # Cenário:
    # User 100 (Old): Bids em Proj A, B, C
    # User 200 (Old): Bids em Proj A, B
    # User 300 (Old): Bids em Proj D (nada a ver)
    # User 999 (NEW): Bids em Proj A (Deve ser similar ao 100 e 200)
    
    data = [
        (100, 1), (100, 2), (100, 3), # Old Worker 1 (Projs 1, 2, 3)
        (200, 1), (200, 2),           # Old Worker 2 (Projs 1, 2)
        (300, 4),                     # Old Worker 3 (Proj 4)
        (999, 1),                     # New Worker (Proj 1) -> Similar a 100 e 200
    ]
    cursor.executemany("INSERT INTO project_bids VALUES (?,?)", data)
    conn.commit()
    conn.close()
    
    # Simular a função _load_similarity_map (Cópia simplificada da sua lógica)
    # Definindo constantes locais
    OLD_WORKER_THRESHOLD = 2 # Para o teste, quem tem >= 2 bids é "Old"
    TOP_K = 5
    
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query("SELECT * FROM project_bids", conn)
        conn.close()
        
        # 1. Identificar Old Workers (100 e 200 devem ser old, 300 e 999 não pelo threshold)
        # Ajuste: No dados acima, 300 tem 1 bid. 999 tem 1 bid.
        bid_counts = df['bidder_id'].value_counts()
        old_worker_ids = set(bid_counts[bid_counts >= OLD_WORKER_THRESHOLD].index)
        
        print(f"Old Workers Identificados: {old_worker_ids}")
        assert 100 in old_worker_ids and 200 in old_worker_ids, "Falha ao identificar Old Workers"
        
        # 2. Calcular Popularidade (Proj 1 tem 3 bids, Proj 2 tem 2, etc.)
        project_popularity = df['project_id'].value_counts().to_dict()
        
        # 3. Mapear Proj -> Old Workers
        project_to_old = defaultdict(list)
        df_old = df[df['bidder_id'].isin(old_worker_ids)]
        for pid, group in df_old.groupby('project_id'):
            project_to_old[pid] = group['bidder_id'].values
            
        # 4. Simular User 999 (New)
        new_user_projects = [1] # Ele deu bid no projeto 1
        
        candidate_scores = defaultdict(float)
        for pid in new_user_projects:
            if pid in project_to_old:
                # Math check: weight = 1 / log(1 + 3) = 1 / log(4) approx 1/1.38 = 0.72
                weight = 1.0 / np.log(1 + project_popularity[pid])
                print(f"Peso do Projeto {pid} (Pop {project_popularity[pid]}): {weight:.4f}")
                
                for old_uid in project_to_old[pid]:
                    candidate_scores[old_uid] += weight
        
        print(f"Scores para o User 999: {dict(candidate_scores)}")
        
        # Validação
        assert 100 in candidate_scores, "User 100 deveria ser similar ao 999 (ambos no proj 1)"
        assert 200 in candidate_scores, "User 200 deveria ser similar ao 999 (ambos no proj 1)"
        assert 300 not in candidate_scores, "User 300 NÃO deveria ser similar (proj diferente)"
        
        print("✅ Lógica de Similaridade: SUCESSO. Associações corretas.")

    finally:
        # Limpeza
        if os.path.exists(db_path):
            os.remove(db_path)

if __name__ == "__main__":
    test_mig_layer_shapes()
    test_similarity_logic()