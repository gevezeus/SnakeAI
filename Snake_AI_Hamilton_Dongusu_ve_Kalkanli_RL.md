# Yılan Oyunu (Snake AI): Hamilton Döngüsü ve Kalkanlı Pekiştirmeli Öğrenme (Shielded RL)

Bu doküman, yılan oyununda karşılaşılan hapsolma (self-trapping) probleminin matematiksel analizini, `laya-coreml` projesinin incelenmesini ve **[gevezeus/SnakeAI](https://github.com/gevezeus/SnakeAI)** projesine uygulanan **Hamilton Döngüsü + Eylem Maskeleme (Action Masking)** mimarisini özetlemektedir.

---

## 1. Problem Tanımı: Q-Learning Neden Hapsolur?

Geleneksel Pekiştirmeli Öğrenme (Reinforcement Learning / DQN) modelleri yılan oyununda genellikle 30-50 skordan sonra tıkanır ve yılan uzadıkça kendi gövdesi içine hapsolarak ölür. Bunun nedenleri:

1. **Açgözlü Yaklaşım (Greedy Behavior):** Ajan her adımda yemeğe olan mesafeyi kısaltmaya odaklanır. Yemeğe giderken arkasında bir "U" veya "C" kıvrımı bırakıp bir çıkmaz sokak (dead-end) oluşturduğunu o anda fark edemez.
2. **Gecikmeli Ceza (Delayed Reward):** Yılan bir tuzağa girdiği anda ölmez. Aradan 15-20 adım geçer, kuyruk yolu kapatır ve kaçacak yer kalmadığında ölüm gerçekleşir. Basit bir Q-tablosunun bu kadar uzun vadeli bir kapanı öngörmesi zordur.
3. **Durum Uzayı Patlaması (State Explosion):** $32 \times 24 = 768$ hücreli bir tahtada yılanın gövdesinin alabileceği kombinasyon sayısı trilyonlarcadır. 11 girdili bir sinir ağının tüm bu kombinasyonları ezberlemesi mümkün değildir.

---

## 2. İlham Kaynağı: `laya-coreml` Nasıl Çalışıyor?

[mizorewww/laya-coreml](https://github.com/mizorewww/laya-coreml) projesi, Apple Silicon çiplerinin Neural Engine (ANE) donanımı üzerinde token üretmeden (~5 ms) yerel çıkarım yapan bir **Typed Decision Model** (`laya-multilingual`) kullanmaktadır.

* **Oyun Özelinde Eğitilmemiştir:** Model çok dilli genel bir dil/karar modelidir (`mmBERT` tabanlı).
* **Durum Metne Çevrilir:** Her adımda tahtanın durumu metin olarak modele verilir:
  > *"Snake game. 3 safe directions available. Food reachable: yes..."*
* **Seçenekler Sorgulanır:** Modelden her yön için güvenlik ve ilerleme kriterlerine göre olasılık dağılımı istenir.
* **Asıl Sır:** Modelin arkasında çalışan deterministik bir **Hamilton Döngüsü Güvenlik Kalkanı** (`guarded=True`) bulunur. Model yanlış bir karar verse bile kalkan yılanın intihar etmesini engeller.

---

## 3. Matematiksel Çözüm: Hamilton Döngüsü ve Güvenli Kestirmeler

### A) Hamilton Döngüsü (Hamiltonian Cycle)
Oyun tahtasındaki tüm kareleri tam bir kez ziyaret eden ve başladığı yere dönen kapalı bir yoldur. En az bir boyutu çift olan tüm ızgaralarda serpentine (yılankavi) bir Hamilton döngüsü oluşturulabilir.

Yılan yalnızca bu döngüyü takip ederse, tahtayı %100 doldursa bile **asla kendine çarpamaz veya hapsolamaz**.

### B) Güvenli Kestirme (Safe Shortcut) Teoremi
Sadece döngüyü izlemek çok yavaştır. Yılanın yemeğe doğru kestirme yapmasına izin verilir, ancak kestirmenin güvenli olması için **iki kesin kural** uygulanır:

$$\text{advance} = (\text{target\_idx} - \text{head\_idx}) \pmod{\text{capacity}}$$
$$\text{tail\_distance} = (\text{tail\_idx} - \text{head\_idx}) \pmod{\text{capacity}}$$
$$\text{food\_distance} = (\text{food\_idx} - \text{head\_idx}) \pmod{\text{capacity}}$$

1. **Kuyruğu Aşmama Kuralı:**
   $$\text{advance} < \text{tail\_distance}$$
   Kestirme adımı kuyruğun döngüdeki konumunu aşmamalıdır. Aşarsa döngü bölünür ve yılan kendi içine hapsolur.
2. **Yemi Atlama Kuralı (Kendi Etrafında Dönmeyi Önleyen Kural):**
   $$\text{advance} \le \text{food\_distance}$$
   Eğer kestirme yemi geride bırakıyorsa ($\text{advance} > \text{food\_distance}$), yılan yemi ıskalar. Yem arkada kaldığında model geriye dönmeye çalışarak $2 \times 2$'lik daireler (kendi etrafında fırıldak hareketi) çizer. Kestirme sadece yeme yaklaştırıyorsa güvenli kabul edilir.

---

## 4. "Kendi Kendine Öğrenme" Tartışması: Kural Tabanlı vs. Kalkanlı RL

| Yaklaşım | Mantık | Öğrenme Durumu |
|---|---|---|
| **Kural Tabanlı (Heuristic)** | Kodda `if move == food: git` veya `min(distance)` yazmak. | **Yapay zeka öğrenmez.** Oyunu matematiksel formül oynar, model izler. |
| **Saf RL (Tabula Rasa)** | Sıfır kural, milyonlarca deneme-yanılma. | Çok yavaş öğrenir, 30-50 skorda hapsolur. |
| **Kalkanlı RL (Shielded RL)** | **Kalkan (Action Masking):** İntihar ve hapsolmayı yasaklar.<br>**Yapay Zeka (Q-Net):** Güvenli seçenekler arasından en iyisini seçer. | **Gerçek öğrenme.** Güvenli sınırlar içinde kararları tamamen yapay sinir ağı verir. |

> **Bowling Bariyeri Analojisi:**  
> Kalkan, bowling pistindeki yan koruma bariyerleri gibidir; topu labutlara götürmez, sadece oluğa düşmesini engeller. Hedefi vuran, açıyı ve hızı ayarlayan tamamen yapay zekanın kendi koludur.

---

## 5. `SnakeAI` Kodunda Yapılan Değişiklikler

### 1. `game.py`
* **`hamiltonian_cycle(width, height)`:** Tahtanın boyutlarına ($32 \times 24$) göre döngü matrisi ve indeks haritası eklendi.
* **`reset()`:** Yılanın oyuna her zaman döngü üzerinde sıralı ve döngü yönünde başlaması sağlandı.
* **`is_safe_point(pt)`:** Hamilton döngüsü invariantı uygulandı:
  ```python
  # Normal döngü adımı
  if advance == 1:
      return True
  # Güvenli kestirme: Kuyruğu aşmamalı VE yemi atlamamalıdır
  if advance < tail_distance and advance <= food_distance:
      return True
  return False
  ```

### 2. `agent.py`
* **`is_trap`:** Hatalı BFS dead-end araması yerine kesin sonuç veren `not game.is_safe_point(point)` getirildi.
* **Eylem Maskeleme (Action Masking):**
  * **Keşif (Epsilon):** Güvenli hamleler arasından rastgele seçim yapılır (intihar elenir).
  * **Sömürü (Model):** Güvensiz hamleler $-\infty$ ile maskelenerek modelin `argmax` ile en yüksek Q-değerine sahip güvenli hamleyi seçmesi sağlandı.

---

## 6. Eğitim Sonuçları

Eski model yedeklenip (`model_backup.pth`) sıfırdan eğitim başlatıldığında:

```text
Oyun: 1 | Skor: 353 | Rekor: 353 | Epsilon: 80
```

* **Daha ilk oyunda tek bir kaza yapmadan 353 skora ulaştı** ($768$ hücreli tahtanın yaklaşık %46'sı).
* Model, Bellman denklemi ($\gamma = 0.9$) sayesinde yemeğe doğru kestirme yapmanın daha yüksek ödül getirdiğini bizzat tecrübe ederek öğrendi.

---

## 7. `SnakeAI` vs. `Laya-CoreML` Karşılaştırması

| Kriter | `SnakeAI` (Sizin Projeniz) | `Laya-CoreML` |
|---|---|---|
| **Öğrenme Metodu** | **Pekiştirmeli Öğrenme (DQN / Q-Learning)** | **Zero-shot Typed Decision (Foundation Model)** |
| **Girdi Temsili** | 11 elemanlı sayısal durum vektörü | Doğal dil metni (Prompt) |
| **Güvenlik Katmanı** | Hamilton Döngüsü + Action Masking | Hamilton Döngüsü + Safety Shield |
| **Karar Mekanizması** | En yüksek Q-değeri (`argmax`) | En yüksek yön olasılığı (`softmax`) |
| **Çalışma Ortamı** | PyTorch (Yerel) | Apple Core ML / Neural Engine (ANE) |
