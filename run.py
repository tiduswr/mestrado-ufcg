import argparse
import torch
import os
from logging import getLogger
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger

# Importe sua classe customizada
from model.mig_deepfm import MIGDeepFM

def run_mig_experiment():
    # 0. Argumentos de Linha de Comando
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume_file', type=str, default=None, 
                        help='Caminho para o arquivo .pth salvo (ex: saved/MIGDeepFM-xxx.pth). Se fornecido, pula a Fase 1.')
    args, _ = parser.parse_known_args()

    # 1. Configuração Inicial
    config_dict = {
        'model': 'MIGDeepFM',
        'is_cold_field': 'is_cold_start', 
        'save_dataset': False,
    }
    
    # Carrega configurações
    config = Config(model=MIGDeepFM, config_dict=config_dict, config_file_list=['config.yaml'])
    init_seed(config['seed'], config['reproducibility'])
    
    # Logger
    init_logger(config)
    logger = getLogger()
    logger.info("--- INICIANDO EXPERIMENTO MIG-DEEPFM ---")

    # 2. Preparação dos Dados
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 3. Inicializa o Modelo
    model = MIGDeepFM(config, dataset).to(config['device'])
    
    # ====================================================
    # LÓGICA DE RETOMADA (RESUME)
    # ====================================================
    if args.resume_file and os.path.exists(args.resume_file):
        logger.info(f"\n>>> CARREGANDO MODELO SALVO: {args.resume_file} <<<")
        logger.info(">>> PULANDO FASE 1 (Pre-training) <<<")
        
        # Carrega o checkpoint
        checkpoint = torch.load(args.resume_file)
        model.load_state_dict(checkpoint['state_dict'])
        
    else:
        # ====================================================
        # FASE 1: PRE-TRAINING (Backbone)
        # ====================================================
        logger.info("\n>>> FASE 1: Pre-training do Backbone (DeepFM) <<<")
        
        trainer_phase1 = Trainer(config, model)
        
        # Treina e Salva
        best_valid_score, _ = trainer_phase1.fit(
            train_data, valid_data, saved=True, show_progress=True
        )
        logger.info(f"Fase 1 Concluída. Melhor modelo salvo em: {trainer_phase1.saved_model_file}")

    # ====================================================
    # FASE 2: META-TRAINING (MIG Layer)
    # ====================================================
    logger.info("\n>>> FASE 2: Treinando Adaptadores MIG (Congelando Backbone) <<<")
    
    # A. Congelar pesos do Backbone (DeepFM)
    for name, param in model.named_parameters():
        if 'mig_layer' in name:
            param.requires_grad = True  # Treina o MIG
        else:
            param.requires_grad = False # Congela o resto
            
    # B. Ajuste de Configuração para Fase 2
    # Recriamos o Trainer para ele reconhecer os novos parâmetros congelados
    trainer_phase2 = Trainer(config, model)
    
    # Treina a Fase 2 (Refinamento)
    best_valid_score_mig, _ = trainer_phase2.fit(
        train_data, valid_data, saved=True, show_progress=True
    )
    
    # ====================================================
    # FASE 3: AVALIAÇÃO FINAL
    # ====================================================
    logger.info("\n>>> FASE 3: Avaliação Final (Test Set) <<<")
    test_result = trainer_phase2.evaluate(test_data, load_best_model=True, show_progress=True)
    logger.info(f"Resultado Final MIG-DeepFM: {test_result}")

if __name__ == '__main__':
    run_mig_experiment()