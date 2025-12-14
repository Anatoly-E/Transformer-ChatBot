#!/usr/bin/env python3
"""
Самый простой запуск чат-бота
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    print("=" * 60)
    print("🤖 Чат-бот с трансформерами - Лабораторная работа")
    print("=" * 60)
    
    # Выбор модели
    print("\nДоступные модели:")
    print("1. microsoft/DialoGPT-small (быстрая, рекомендуется)")
    print("2. microsoft/DialoGPT-medium")
    print("3. gpt2")
    
    choice = input("\nВыберите модель (1-3, по умолчанию 1): ").strip()
    
    if choice == '2':
        model_name = "microsoft/DialoGPT-medium"
    elif choice == '3':
        model_name = "gpt2"
    else:
        model_name = "microsoft/DialoGPT-small"
    
    print(f"\nЗагрузка модели {model_name}...")
    
    # Инициализация
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    print(f"✅ Модель загружена на {device}")
    print("\n" + "=" * 60)
    print("💬 Начните общение (напишите 'выход' для завершения)")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("\n👤 Вы: ").strip()
            
            if user_input.lower() in ['выход', 'exit', 'quit', 'q']:
                print("👋 До свидания!")
                break
            
            if not user_input:
                continue
            
            # Форматируем промпт
            prompt = f"Human: {user_input}\nAssistant:"
            
            # Токенизация
            inputs = tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=200
            ).to(device)
            
            # Генерация
            print("🤖 Думаю...", end='', flush=True)
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=150,
                    temperature=0.8,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            # Декодирование
            response = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            print("\r" + " " * 30, end='\r')  # Очищаем строку
            print(f"🤖 Бот: {response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Завершение работы...")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}")
            print("Попробуйте еще раз")

if __name__ == "__main__":
    main()