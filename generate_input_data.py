import sqlite3
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# CONFIGURAÇÕES
# ==========================================
DB_NAME = "../freelancers.db" 
DATASET_NAME = 'freelancer_project'

# Diretório final onde o RecBole vai ler os dados
OUTPUT_DIR = os.path.join('dataset', DATASET_NAME)

# Definição de Warm Users (Quem tem MENOS que isso será removido)
COLD_START_THRESHOLD = 60

# Limite de Skills
MAX_SEQ_LENGTH = 100 

def process_skills(seq_str, separator='|'):
    if pd.isna(seq_str) or seq_str == '':
        return ''
    items = str(seq_str).split(separator)
    unique_items = sorted(list(set(items)))
    if len(unique_items) > MAX_SEQ_LENGTH:
        unique_items = unique_items[:MAX_SEQ_LENGTH]
    return separator.join(unique_items)

def process_dataset():
    scaler = MinMaxScaler()

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📁 Diretório de saída: {OUTPUT_DIR}")

    print(f"🔌 Conectando ao banco {DB_NAME}...")
    conn = sqlite3.connect(DB_NAME)

    try:
        # ==============================================================================
        # 1. GERAR ARQUIVO DE INTERAÇÕES (.inter)
        # ==============================================================================
        print("\n[1/3] Processando Interações (.inter)...")
        
        query_inter = """
        SELECT 
            bidder_id as user_id,
            project_id as item_id,
            time_submitted as timestamp
        FROM project_bids
        """
        df_inter = pd.read_sql_query(query_inter, conn)
        df_inter['rating'] = 1

        # --- FILTRAGEM: MANTER APENAS WARM USERS ---
        print(f"   -> Contando interações por usuário...")
        user_counts = df_inter['user_id'].value_counts()
        
        # Identifica quem são os usuários "Quentes" (>= 60)
        warm_users = user_counts[user_counts >= COLD_START_THRESHOLD].index
        
        print(f"   -> Filtrando dataset...")
        initial_len = len(df_inter)
        
        # Mantém apenas as linhas onde o user_id está na lista de warm_users
        df_inter = df_inter[df_inter['user_id'].isin(warm_users)]
        
        final_len = len(df_inter)
        removed_count = initial_len - final_len
        
        print(f"   ✂️  Interações removidas (Cold Start): {removed_count}")
        print(f"   🔥 Usuários Warm mantidos: {len(warm_users)}")

        # Renomear (SEM is_cold_start)
        df_inter = df_inter.rename(columns={
            'user_id': 'user_id:token',
            'item_id': 'item_id:token',
            'rating': 'rating:float',
            'timestamp': 'timestamp:float'
        })

        output_inter = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.inter")
        df_inter.to_csv(output_inter, index=False, sep=',')
        print(f"   ✅ Salvo: {output_inter}")

        # Guardar IDs válidos para filtrar os próximos arquivos
        valid_user_ids = set(df_inter['user_id:token'].unique())
        valid_item_ids = set(df_inter['item_id:token'].unique())

        # ==============================================================================
        # 2. GERAR ARQUIVO DE USUÁRIOS (.user)
        # ==============================================================================
        print("\n[2/3] Processando Usuários (.user)...")
        
        query_user = """
        SELECT
            um.user_id,
            um.country,
            um.hourlyrate,
            um.freelancer_reputation,
            GROUP_CONCAT(us.skill_id, '|') as user_skills
        FROM 
            users_main um
        LEFT JOIN 
            users_skills us ON um.user_id = us.user_id
        GROUP BY
            um.user_id
        """
        df_user = pd.read_sql_query(query_user, conn)

        # Filtrar: Manter apenas usuários que sobraram no .inter
        print(f"   -> Filtrando usuários órfãos (que foram removidos no passo anterior)...")
        df_user = df_user[df_user['user_id'].isin(valid_user_ids)]

        # Tratar Nulos e Skills
        df_user['country'] = df_user['country'].fillna('Unknown')
        df_user['hourlyrate'] = df_user['hourlyrate'].fillna(0.0)
        df_user['freelancer_reputation'] = df_user['freelancer_reputation'].fillna(0.0)
        df_user['user_skills'] = df_user['user_skills'].fillna('')
        df_user['user_skills'] = df_user['user_skills'].apply(process_skills)

        # Normalização
        print("   -> Normalizando hourlyrate e reputation...")
        if not df_user.empty:
            df_user[['hourlyrate']] = scaler.fit_transform(df_user[['hourlyrate']])
            df_user[['freelancer_reputation']] = scaler.fit_transform(df_user[['freelancer_reputation']])

        # Renomear
        df_user = df_user.rename(columns={
            'user_id': 'user_id:token',
            'country': 'country:token',
            'hourlyrate': 'hourlyrate:float',
            'freelancer_reputation': 'reputation:float',
            'user_skills': 'user_skills:token_seq'
        })

        output_user = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.user")
        df_user.to_csv(output_user, index=False, sep=',')
        print(f"   ✅ Salvo: {output_user}")

        # ==============================================================================
        # 3. GERAR ARQUIVO DE ITENS (.item)
        # ==============================================================================
        print("\n[3/3] Processando Itens/Projetos (.item)...")
        
        query_item = """
        SELECT
            pm.project_id,
            pm.owner_id,
            pm.language,
            (pm.budget_minimum + pm.budget_maximum) / 2.0 AS budget_avg,
            GROUP_CONCAT(pj.job_id, '|') AS required_skills
        FROM 
            projects_main pm
        LEFT JOIN 
            project_jobs pj ON pm.project_id = pj.project_id
        GROUP BY
            pm.project_id
        """
        df_item = pd.read_sql_query(query_item, conn)

        # Filtrar: Manter apenas itens que sobraram no .inter
        # (Isso remove projetos que só tinham lances de usuários cold start)
        print(f"   -> Filtrando projetos sem lances válidos...")
        df_item = df_item[df_item['project_id'].isin(valid_item_ids)]

        # Tratar Nulos e Skills
        df_item['language'] = df_item['language'].fillna('en')
        df_item['budget_avg'] = df_item['budget_avg'].fillna(0.0)
        df_item['required_skills'] = df_item['required_skills'].fillna('')
        df_item['required_skills'] = df_item['required_skills'].apply(process_skills)

        # Normalização
        print("   -> Normalizando budget_avg...")
        if not df_item.empty:
            df_item[['budget_avg']] = scaler.fit_transform(df_item[['budget_avg']])

        # Renomear
        df_item = df_item.rename(columns={
            'project_id': 'item_id:token',
            'owner_id': 'owner_id:token',
            'language': 'project_language:token',
            'budget_avg': 'budget_avg:float',
            'required_skills': 'required_skills:token_seq'
        })

        output_item = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.item")
        df_item.to_csv(output_item, index=False, sep=',')
        print(f"   ✅ Salvo: {output_item}")

    except Exception as e:
        print(f"\n❌ Erro durante o processamento: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()
        print("\n🏁 Processo finalizado (Apenas Warm Users).")

if __name__ == "__main__":
    process_dataset()