#!/bin/bash
# Bulunduğumuz klasöre git
cd "$(dirname "$0")"

# Sanal ortamın yolunu tanımla
VENV_PATH="$HOME/.venvs/snakeAI/bin/python"

# Eğer sanal ortam varsa oyunu başlat, yoksa hata ver
if [ -f "$VENV_PATH" ]; then
    echo "SnakeAI Başlatılıyor..."
    "$VENV_PATH" agent.py
else
    echo "Hata: Sanal ortam bulunamadı!"
    echo "Lütfen ~/.venvs/snakeAI klasörünün varlığından emin olun."
    read -p "Kapatmak için Enter'a basın..."
fi
