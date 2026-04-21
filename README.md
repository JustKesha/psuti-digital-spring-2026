<img alt="Банер" src="banner.png">

# Классификация Сетевого Трафика

[![Олимпиада: «Цифровая весна 2026»](https://img.shields.io/badge/Олимпиада-«Цифровая_весна_2026»-green?labelColor=070707)](https://vk.com/olymp_psuti)
[![Номинация: «Искусственный интеллект»](https://img.shields.io/badge/Номинация-«Искусственный_интеллект»-yellow?labelColor=070707)](https://vk.com/wall-68284831_499)
[![Университет: ПГУТИ](https://img.shields.io/badge/Университет-ПГУТИ-gray?labelColor=070707)](https://www.psuti.ru)
[![Лицензия: MIT](https://img.shields.io/badge/Лицензия-MIT-blue?labelColor=070707)](LICENSE)

Решение задания №1 олимпиады «[Цифровая весна 2026](https://vk.com/olymp_psuti)» от [ПГУТИ](https://www.psuti.ru), номинация «[Искусственный интеллект](https://vk.com/wall-68284831_499)».

<br>

## Задача

Классификация сетевых пакетов на `HTTP`, `FTP`, `SSH`, `DNS`, `P2P`.  
Каждый образец - 512 числовых признаков.

Ограничения:
- Модель должна содержать не более 8191 параметра;
- Использование предобученных моделей запрещено;
- Feature engineering — только детерминированными математическими методами.

Описание задания: [TASK.md](./TASK.md#описание).

<br>

## Решение

Использован «Random Forest» со статистическим сжатием признаков (15 фич).  
Модель укладывается в лимит (240 параметров) и даёт 100% точность на валидации.

### Структура

```
├── data/...         | Входные данные
├── main.py          | Единый исполняемый файл
├── predictions.txt  | Результат классификации
└── requirements.txt | Зависимости
```

Решение оформлено в виде [единого скрипта](./main.py) для простоты проверки.

### Требования

- Python 3.10.11+
- Pip 26.0.1+

#### Установка зависимостей:

    pip install -r requirements.txt

### Запуск

    python main.py

Результат появится в файле [predictions.txt](./predictions.txt).

<br>

<img alt="Стикер" src="https://media.tenor.com/a2m-Y3dLmD0AAAAi/mona-github-loading-github.gif" width="32px">