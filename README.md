# ASTL — умный светофор v1

Адаптивное управление фазами светофора по данным камеры. YOLOv8n (TFLite, INT8) считает транспорт и пешеходов, конечный автомат переключает фазы по метрике Person-Throughput (люди в час), а реле на Raspberry Pi 4 управляют лампами через GPIO.

Следующая версия с моделированием перекрёстка: [astl_v2.0](https://github.com/Atambek07/astl_v2.0).

## Что внутри

- `smart-traffic-light/`: код MVP: детектор (OpenCV + TFLite), логика фаз (gap-out, max-green, приоритет спецтранспорта), GPIO-контроллер с режимом MOCK, веб-интерфейс на Flask, автотесты.
- `docs/`: техническая документация.

## Быстрый старт (ноутбук)

```bash
cd smart-traffic-light
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-laptop.txt
python main.py --config config.yaml
```

Подробно:
- [smart-traffic-light/README.md](smart-traffic-light/README.md): обзор и запуск
- [RASPBERRY_PI_4_DEPLOY.md](smart-traffic-light/RASPBERRY_PI_4_DEPLOY.md): установка на Raspberry Pi 4
- [HARDWARE_WIRING.md](smart-traffic-light/HARDWARE_WIRING.md): схема подключения реле
- [USER_GUIDE.md](smart-traffic-light/USER_GUIDE.md): руководство пользователя

## Лицензия

[MIT](LICENSE)
