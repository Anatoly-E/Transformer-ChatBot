"""
Скрипт для обучения модели
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import CornellDataLoader
from src.trainer import ChatBotTrainer
import yaml

def main():
    # Загрузка конфигурации
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Загрузка данных
    loader = CornellDataLoader(config)
    dialogues = loader.load_processed_data()
    
    if not dialogues:
        print("❌ Нет данных для обучения")
        return
    
    # Обучение модели
    trainer = ChatBotTrainer(config)
    trainer.train(dialogues)
    
    # Сохранение модели
    model_path = f"{config['paths']['models_dir']}/trained/chatbot_final"
    trainer.save_model(model_path)

if __name__ == "__main__":
    main()