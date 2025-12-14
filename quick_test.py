#!/usr/bin/env python3
"""
Быстрый тест для проверки работоспособности
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_transformers():
    """Тест базовой функциональности transformers"""
    print("🧪 Тестирование transformers...")
    
    try:
        # Тест 1: Загрузка токенизатора
        print("1. Загрузка токенизатора...")
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        
        # Важно: устанавливаем pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("✅ Токенизатор загружен")
        
        # Тест 2: Загрузка модели
        print("2. Загрузка модели...")
        model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        print(f"✅ Модель загружена на {device}")
        
        # Тест 3: Генерация текста с правильными параметрами
        print("3. Тест генерации...")
        input_text = "Hello, how are you?"
        
        # Правильная токенизация
        inputs = tokenizer(
            input_text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=50
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],  # передаем явно
                max_length=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"✅ Генерация успешна")
        print(f"   Вход: {input_text}")
        print(f"   Ответ: {response}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_simple_chat():
    """Простой тест чата"""
    print("\n💬 Тест простого чата...")
    
    try:
        # Используем простой подход без сложных импортов
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
        model.to(device)
        model.eval()
        
        test_phrases = ["Hi there!", "What can you do?", "Tell me a joke"]
        
        for phrase in test_phrases:
            print(f"\n[User]: {phrase}")
            
            # Форматируем промпт
            prompt = f"Human: {phrase}\nAssistant:"
            
            inputs = tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=100
            ).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=150,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            print(f"[Bot]: {response}")
        
        return True
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Quick Test для ChatBot Transformer")
    print("=" * 60)
    
    success = test_transformers()
    
    if success:
        print("\n" + "=" * 60)
        print("✅ Все тесты пройдены успешно!")
        print("=" * 60)
        
        # Предлагаем протестировать чат
        print("\nХотите протестировать простой чат? (y/n): ", end='')
        choice = input().strip().lower()
        
        if choice == 'y':
            test_simple_chat()
    else:
        print("\n❌ Тесты не пройдены. Проверьте установку зависимостей.")
        
    print("\nДля установки зависимостей выполните:")
    print("pip install torch transformers")