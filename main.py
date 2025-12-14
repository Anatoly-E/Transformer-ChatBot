#!/usr/bin/env python3
"""
Главный файл для управления чат-ботом с трансформерами
"""
import os
import sys
import json
import argparse
from pathlib import Path

# Добавляем src в путь Python
sys.path.append(str(Path(__file__).parent / "src"))

import torch

def load_config(config_path="config.json"):
    """Загрузка конфигурации из JSON"""
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        # Конфигурация по умолчанию
        return {
            "paths": {
                "data_dir": "./data/cornell_movie_dialogs",
                "processed_dir": "./data/processed",
                "models_dir": "./models",
                "movie_lines": "movie_lines.txt",
                "movie_conversations": "movie_conversations.txt"
            },
            "model": {
                "pretrained_name": "microsoft/DialoGPT-small"
            },
            "training": {
                "max_length": 128,
                "batch_size": 2,
                "epochs": 2,
                "learning_rate": 3e-5,
                "warmup_steps": 50
            },
            "generation": {
                "max_length": 60,
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 40,
                "repetition_penalty": 1.1
            }
        }

def setup_directories(config):
    """Создание необходимых директорий"""
    dirs = [
        config['paths']['processed_dir'],
        os.path.join(config['paths']['models_dir'], "trained"),
        os.path.join(config['paths']['models_dir'], "pretrained")
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(
        description='ChatBot Transformer - Лабораторная работа',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python main.py --mode download      # Подготовка данных
  python main.py --mode train         # Обучение модели
  python main.py --mode chat          # Интерактивный чат (по умолчанию)
  python main.py --mode test          # Тестирование
  
Доступные модели:
  microsoft/DialoGPT-small    (рекомендуется для начала)
  microsoft/DialoGPT-medium
  microsoft/DialoGPT-large
  gpt2
  distilgpt2
        """
    )
    parser.add_argument('--mode', choices=['train', 'chat', 'test', 'download'],
                       default='chat', help='Режим работы')
    parser.add_argument('--model', type=str, 
                       default='microsoft/DialoGPT-small',
                       help='Имя предобученной модели')
    parser.add_argument('--simple', action='store_true',
                       help='Использовать простую версию (без обучения)')
    
    args = parser.parse_args()
    
    # Загрузка конфигурации
    config = load_config()
    
    # Обновление конфигурации
    config['model']['pretrained_name'] = args.model
    
    # Создание директорий
    setup_directories(config)
    
    print("=" * 60)
    print("🤖 ChatBot Transformer - Лабораторная работа")
    print("=" * 60)
    print(f"Режим: {args.mode}")
    print(f"Модель: {config['model']['pretrained_name']}")
    print(f"Устройство: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("=" * 60)
    
    # Если выбран простой режим
    if args.simple or args.mode == 'chat':
        print("\n🚀 Запуск в простом режиме (без обучения)...")
        from simple_chat import SimpleChatBot
        bot = SimpleChatBot(config['model']['pretrained_name'])
        bot.chat()
        return
    
    if args.mode == 'download':
        # Подготовка данных
        print("\n📥 Подготовка данных Cornell...")
        try:
            from data_loader import CornellDataLoader
            data_loader = CornellDataLoader(config)
            dialogues = data_loader.load_and_preprocess(max_dialogues=1000)
            print(f"✅ Загружено {len(dialogues)} диалогов")
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            print("\n📋 Создание тестовых данных...")
            # Создаем тестовые данные
            test_dialogues = [
                {"question": "Hello, how are you?", "answer": "I'm good, thank you! How about you?"},
                {"question": "What's your name?", "answer": "I'm a chatbot trained to assist you."},
                {"question": "What can you do?", "answer": "I can chat with you and answer questions."},
                {"question": "Tell me a joke", "answer": "Why don't scientists trust atoms? Because they make up everything!"},
            ] * 25
            
            from data_loader import CornellDataLoader
            data_loader = CornellDataLoader(config)
            
            # Сохраняем тестовые данные
            processed_file = Path(config['paths']['processed_dir']) / "dialogues.pkl"
            import pickle
            with open(processed_file, 'wb') as f:
                pickle.dump(test_dialogues, f)
            
            print(f"✅ Создано {len(test_dialogues)} тестовых диалогов")
        
    elif args.mode == 'train':
        # Обучение модели
        print("\n🎓 Обучение модели...")
        
        try:
            from data_loader import CornellDataLoader
            from trainer import ChatBotTrainer
            
            # Загрузка данных
            data_loader = CornellDataLoader(config)
            dialogues = data_loader.load_processed_data()
            
            if not dialogues:
                print("❌ Нет данных для обучения.")
                print("Сначала запустите: python main.py --mode download")
                return
            
            print(f"📊 Начинаем обучение на {len(dialogues)} диалогах...")
            
            # Обучение
            trainer = ChatBotTrainer(config)
            trainer.train(dialogues)
            
            # Сохранение модели
            model_path = os.path.join(config['paths']['models_dir'], "trained", "chatbot_final")
            trainer.save_model(model_path)
            print(f"✅ Модель сохранена в {model_path}")
            
        except Exception as e:
            print(f"❌ Ошибка при обучении: {e}")
            import traceback
            traceback.print_exc()
        
    elif args.mode == 'chat':
        # Интерактивный чат
        print("\n💭 Запуск интерактивного чата...")
        
        try:
            from chatbot import ChatBot
            
            chatbot = ChatBot(config)
            
            # Пробуем загрузить обученную модель
            trained_model_path = os.path.join(config['paths']['models_dir'], "trained", "chatbot_final")
            if os.path.exists(trained_model_path):
                print(f"Загрузка обученной модели: {trained_model_path}")
                chatbot.load_custom_model(trained_model_path)
            else:
                print(f"Загрузка предобученной модели: {config['model']['pretrained_name']}")
                chatbot.load_pretrained_model()
            
            chatbot.interactive_chat()
            
        except Exception as e:
            print(f"❌ Ошибка при запуске чата: {e}")
            print("\n🔄 Запускаем простую версию...")
            from simple_chat import SimpleChatBot
            bot = SimpleChatBot(config['model']['pretrained_name'])
            bot.chat()
        
    elif args.mode == 'test':
        # Тестирование
        print("\n🧪 Тестирование модели...")
        
        test_phrases = [
            "Hello, how are you?",
            "What can you do?",
            "Tell me a joke",
            "What's your favorite movie?",
            "What do you think about AI?"
        ]
        
        try:
            from chatbot import ChatBot
            
            chatbot = ChatBot(config)
            chatbot.load_pretrained_model()
            
            for phrase in test_phrases:
                print(f"\n[User]: {phrase}")
                response = chatbot.generate_response(phrase)
                print(f"[Bot]: {response}")
                print("-" * 40)
                
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            print("\n🔄 Тестируем простую версию...")
            from simple_chat import SimpleChatBot
            bot = SimpleChatBot(config['model']['pretrained_name'])
            
            for phrase in test_phrases:
                print(f"\n[User]: {phrase}")
                response = bot.generate_response(phrase)
                print(f"[Bot]: {response}")
                print("-" * 40)

if __name__ == "__main__":
    main()