import sqlite3
import os

DB_NAME = "../freelancers.db"

def descrever_banco(caminho_db):
    if not os.path.exists(caminho_db):
        print("Arquivo não encontrado.")
        return

    conn = sqlite3.connect(caminho_db)
    cursor = conn.cursor()

    # Tabelas identificadas no seu código de processamento
    tabelas_alvo = [
        'users_main', 'users_skills', 
        'projects_main', 'project_jobs', 
        'project_bids'
    ]

    print(f"{'='*60}")
    print(f"RESUMO DO BANCO DE DADOS: {DB_NAME}")
    print(f"Tamanho em disco: {os.path.getsize(caminho_db) / (1024**3):.2f} GB")
    print(f"{'='*60}\n")

    for tabela in tabelas_alvo:
        print(f"📊 TABELA: {tabela}")
        
        # 1. Contagem de registros (Volume)
        cursor.execute(f"SELECT COUNT(*) FROM {tabela}")
        total = cursor.fetchone()[0]
        print(f"   Total de registros: {total:,}".replace(',', '.'))

        # 2. Estrutura de Colunas
        cursor.execute(f"PRAGMA table_info({tabela})")
        colunas = cursor.fetchall()
        
        print(f"   {'Nome':<20} | {'Tipo':<12} | {'PK?'}")
        print(f"   {'-'*40}")
        for col in colunas:
            # col[1] = nome, col[2] = tipo, col[5] = PK (1 ou 0)
            pk = "🔑" if col[5] == 1 else ""
            print(f"   {col[1]:<20} | {col[2]:<12} | {pk}")
        
        # 3. Amostra de Relacionamento (Exemplo de IDs)
        # Ajuda a entender o formato do dado (se é string, int, etc)
        cursor.execute(f"SELECT * FROM {tabela} LIMIT 1")
        amostra = cursor.fetchone()
        print(f"   Exemplo de dado: {amostra}")
        
        print("\n" + "-"*60 + "\n")

    conn.close()

if __name__ == "__main__":
    descrever_banco(DB_NAME)