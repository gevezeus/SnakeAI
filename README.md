# SnakeAI: Reinforcement Learning ile Yılan Oyunu 🐍🤖

Bu proje, bir yapay zeka ajanının **Deep Q-Learning (DQN)** algoritmasını kullanarak Snake (Yılan) oyununu kendi kendine nasıl oynayacağını öğrenmesini sağlar. 

## 🚀 Özellikler
- **Deep Q-Learning:** PyTorch kullanılarak geliştirilmiş sinir ağı tabanlı öğrenme yapısı.
- **State Yönetimi:** Yılanın çevresindeki tehlikeleri, yemeğin yönünü ve kendi hareket yönünü algılayan 11 farklı durum parametresi.
- **Görselleştirme:** Pygame kütüphanesi ile oyunun canlı takibi.
- **Modüler Yapı:** Kolayca özelleştirilebilir ajan, oyun motoru ve model dosyaları.

## 🛠️ Kurulum

Projenizi çalıştırmak için Python 3.x yüklü olmalıdır.

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/gevezeus/SnakeAI.git
   cd SnakeAI
   ```

2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

3. Eğitimi veya oyunu başlatın:
   ```bash
   python agent.py
   ```

## 🧠 Nasıl Çalışır?

Ajan (Agent), her adımda oyundan bir **durum (state)** alır, bu durumu sinir ağına iletir ve bir **aksiyon (action)** seçer. Yaptığı hareket sonucunda bir **ödül (reward)** kazanır veya ceza alır. Zamanla, toplam ödülü maksimize edecek en iyi hamleleri yapmayı öğrenir.

## 📁 Dosya Yapısı
- \`agent.py\`: Öğrenme sürecini yöneten ana ajan sınıfı.
- \`game.py\`: Pygame tabanlı Snake oyun motoru.
- \`model.py\`: Sinir ağı mimarisi ve eğitim algoritması.
- \`model/model.pth\`: Eğitilmiş modelin kayıtlı hali.

---
Bu proje **Turgut Şimşek** tarafından geliştirilmiştir. Blog yazısı ve detaylar için takipte kalın! ⚡
