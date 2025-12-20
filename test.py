import torch
import numpy as np
import pandas as pd
import sqlite3
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, log_loss
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed

# Importe sua classe
from model.mig_deepfm import MIGDeepFM

# ==============================================================================
# CONFIGURAÇÃO
# ==============================================================================
SAVED_MODEL_FILE = 'saved/MIGDeepFM-Dec-14-2025_22-06-26.pth' 
DB_PATH = "../freelancers.db"
COLD_THRESHOLD = 60 

def get_cold_users_from_db():
    print("🔌 Conectando ao SQLite para buscar Cold Users...")
    conn = sqlite3.connect(DB_PATH)
    
    # 1. Identificar Cold Users
    df_bids = pd.read_sql_query("SELECT bidder_id FROM project_bids", conn)
    counts = df_bids['bidder_id'].value_counts()
    cold_ids = counts[counts < COLD_THRESHOLD].index.tolist()
    
    if not cold_ids:
        print("❌ Nenhum usuário Cold encontrado no Banco!")
        return [], []

    print(f"❄️  Encontrados {len(cold_ids)} usuários Cold Start no banco.")

    # 2. Pegar Metadados (Limitado a 2000 para teste rápido)
    ids_str = ','.join(map(str, cold_ids[:2000]))
    
    query_users = f"""
        SELECT um.user_id, um.country, um.hourlyrate, um.freelancer_reputation, 
               GROUP_CONCAT(us.skill_id, '|') as user_skills
        FROM users_main um
        LEFT JOIN users_skills us ON um.user_id = us.user_id
        WHERE um.user_id IN ({ids_str})
        GROUP BY um.user_id
    """
    df_users = pd.read_sql_query(query_users, conn)
    
    # 3. Pegar interações reais
    query_inter = f"""
        SELECT bidder_id as user_id, project_id as item_id 
        FROM project_bids 
        WHERE bidder_id IN ({ids_str})
    """
    df_inter = pd.read_sql_query(query_inter, conn)
    
    conn.close()
    return df_users, df_inter

def safe_map(token, field_name, dataset):
    token_map = dataset.field2token_id[field_name]
    if token in token_map:
        return token_map[token]
    return 0 

def safe_seq_map(seq_str, field_name, dataset, max_len=50):
    if not seq_str: return [0] * max_len
    tokens = str(seq_str).split('|')
    token_map = dataset.field2token_id[field_name]
    ids = []
    for t in tokens:
        if t in token_map:
            ids.append(token_map[t])
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [0] * (max_len - len(ids))
    return ids

def run_simulation():
    # 1. Carrega Modelo e Dataset Base (Warm)
    print(f"🔄 Carregando modelo base: {SAVED_MODEL_FILE}")
    
    config_dict = {
        'model': 'MIGDeepFM',
        'is_cold_field': 'is_cold_start',
        'eval_batch_size': 4096,
        'seq_separator': '|', # Importante
        'load_col': {
            'inter': ['user_id', 'item_id', 'rating', 'timestamp'],
            'user': ['user_id', 'country', 'hourlyrate', 'reputation', 'user_skills'],
            'item': ['item_id', 'owner_id', 'project_language', 'budget_avg', 'required_skills']
        }
    }
    
    config = Config(model=MIGDeepFM, config_dict=config_dict, config_file_list=['config.yaml'])
    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config) 
    
    model = MIGDeepFM(config, dataset).to(config['device'])
    checkpoint = torch.load(SAVED_MODEL_FILE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    print("✅ Modelo carregado!")

    # 2. Busca Dados Cold Externos
    df_users, df_inter = get_cold_users_from_db()
    if df_inter.empty: return

    # Normalização
    scaler = MinMaxScaler()
    df_users[['hourlyrate']] = scaler.fit_transform(df_users[['hourlyrate']].fillna(0))
    df_users[['freelancer_reputation']] = scaler.fit_transform(df_users[['freelancer_reputation']].fillna(0))

    print("🚀 Iniciando Inferência Simulada...")
    
    y_true = []
    y_pred = []
    
    # Cache Users
    user_features = {}
    for _, row in df_users.iterrows():
        uid = row['user_id']
        user_features[uid] = {
            'country': safe_map(row['country'], 'country', dataset),
            'hourlyrate': row['hourlyrate'],
            'reputation': row['freelancer_reputation'],
            'skills': safe_seq_map(row['user_skills'], 'user_skills', dataset)
        }

    device = config['device']
    batch_size = 100
    interactions_list = df_inter.to_dict('records')
    
    for i in range(0, len(interactions_list), batch_size):
        batch = interactions_list[i:i+batch_size]
        
        # Listas para construir o Tensor
        user_ids_list = [] 
        item_ids_list = []
        is_cold_list = []
        
        # User Features
        countries = []
        rates = []
        reps = []
        skills = []
        
        for idx, row in enumerate(batch):
            uid = row['user_id']
            iid_token = str(row['item_id'])
            
            if uid not in user_features: continue
            if iid_token not in dataset.field2token_id['item_id']: continue
            
            real_iid = dataset.field2token_id['item_id'][iid_token]
            u_feat = user_features[uid]
            
            # --- POSITIVO ---
            user_ids_list.append(0) 
            item_ids_list.append(real_iid)
            is_cold_list.append(1) 
            
            countries.append(u_feat['country'])
            rates.append(u_feat['hourlyrate'])
            reps.append(u_feat['reputation'])
            skills.append(u_feat['skills'])
            
            # --- NEGATIVO (Random) ---
            rand_item = np.random.randint(1, dataset.item_num)
            
            user_ids_list.append(0)
            item_ids_list.append(rand_item)
            is_cold_list.append(1)
            
            countries.append(u_feat['country'])
            rates.append(u_feat['hourlyrate'])
            reps.append(u_feat['reputation'])
            skills.append(u_feat['skills'])
            
            y_true.extend([1, 0])

        if not user_ids_list: continue

        from recbole.data.interaction import Interaction
        
        # --- CORREÇÃO 1: TIPAGEM EXPLÍCITA (DTYPE) ---
        interaction_dict = {
            'user_id': torch.tensor(user_ids_list, dtype=torch.long, device=device), # IDs sempre LONG
            'item_id': torch.tensor(item_ids_list, dtype=torch.long, device=device), # IDs sempre LONG
            'country': torch.tensor(countries, dtype=torch.long, device=device),     # IDs sempre LONG
            
            'is_cold_start': torch.tensor(is_cold_list, dtype=torch.float, device=device),
            'hourlyrate': torch.tensor(rates, dtype=torch.float, device=device),
            'reputation': torch.tensor(reps, dtype=torch.float, device=device),
            
            'user_skills': torch.tensor(skills, dtype=torch.long, device=device),    # Skills são IDs
            'user_skills_len': torch.tensor([len(s) for s in skills], dtype=torch.long, device=device),
        }
        
        # --- A MÁGICA: INJETAR FEATURES DO ITEM ---
        batch_item_ids_numpy = interaction_dict['item_id'].cpu().numpy()
        known_float_fields = ['budget_avg'] 

        for key in dataset.item_feat:
            if key == 'item_id': continue 
            
            feat_series = dataset.item_feat[key]
            batch_values_numpy = feat_series.values[batch_item_ids_numpy]
            
            # 1. SEQUÊNCIA (Listas)
            if batch_values_numpy.dtype == 'O':
                cleaned_seqs = []
                max_batch_len = 0
                for seq in batch_values_numpy:
                    if isinstance(seq, (np.ndarray, list)):
                        clean_arr = sorted(list(set(seq)))
                    else:
                        clean_arr = []
                    cleaned_seqs.append(clean_arr)
                    if len(clean_arr) > max_batch_len: max_batch_len = len(clean_arr)
                
                if max_batch_len == 0: max_batch_len = 1
                
                padded_matrix = np.zeros((len(batch_values_numpy), max_batch_len), dtype=np.int64)
                lengths_list = []
                for k, seq_arr in enumerate(cleaned_seqs):
                    l = len(seq_arr)
                    if l > 0: padded_matrix[k, :l] = seq_arr
                    lengths_list.append(l)

                # CORREÇÃO 2: Dtype Long para sequências de ID
                interaction_dict[key] = torch.tensor(padded_matrix, dtype=torch.long, device=device)
                interaction_dict[f'{key}_len'] = torch.tensor(lengths_list, dtype=torch.long, device=device)
                
            # 2. FLOAT (Budget)
            elif key in known_float_fields or batch_values_numpy.dtype == np.float64:
                batch_values_numpy = np.nan_to_num(batch_values_numpy, nan=0.0)
                interaction_dict[key] = torch.tensor(batch_values_numpy, dtype=torch.float, device=device)
            
            # 3. TOKEN (Owner, Language)
            else:
                if batch_values_numpy.dtype == np.float64 or batch_values_numpy.dtype == np.float32:
                     batch_values_numpy = np.nan_to_num(batch_values_numpy, nan=0)
                
                # CORREÇÃO 3: Forçar Long para tokens únicos
                interaction_dict[key] = torch.tensor(batch_values_numpy.astype(np.int64), dtype=torch.long, device=device)

        if 'timestamp' not in interaction_dict:
             interaction_dict['timestamp'] = torch.zeros(len(user_ids_list), dtype=torch.float, device=device)

        # --- CORREÇÃO 4: SANITIZAÇÃO AUTOMÁTICA FINAL (A mais importante) ---
        # Garante que nada passe errado para o modelo
        if hasattr(model, 'token_field_names'):
            for field in model.token_field_names:
                if field in interaction_dict:
                    if interaction_dict[field].dtype != torch.long:
                        interaction_dict[field] = interaction_dict[field].long()

        if hasattr(model, 'float_field_names'):
             for field in model.float_field_names:
                if field in interaction_dict:
                    if interaction_dict[field].dtype != torch.float:
                        interaction_dict[field] = interaction_dict[field].float()

        inter_tensor = Interaction(interaction_dict)
        
        with torch.no_grad():
            scores = model.predict(inter_tensor)
            y_pred.extend(scores.cpu().numpy())
            
        print(f"Processado: {i}/{len(interactions_list)}", end='\r')

    print("\n" + "="*40)
    print("❄️  RESULTADO FINAL COLD START (SIMULAÇÃO)")
    print("="*40)
    
    if len(y_true) > 0:
        auc = roc_auc_score(y_true, y_pred)
        ll = log_loss(y_true, y_pred)
        print(f"✅ AUC COLD:     {auc:.4f}")
        print(f"✅ LogLoss COLD: {ll:.4f}")
    else:
        print("❌ Dados insuficientes.")

if __name__ == '__main__':
    run_simulation()