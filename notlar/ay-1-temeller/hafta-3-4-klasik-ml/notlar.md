# Hafta 3–4 — Klasik Makine Öğrenmesi

**Bu iki haftanın amacı tek cümleyle:** İlk kez bir yapay zekâ **modeli kurmak** — veriye bakıp kendi kendine kural öğrenen ve yeni bir yolcu için tahmin yapan bir program.

**Notebook (Hafta 3):** `kod/ay-1/hafta-3/hafta-3-ilk-model.ipynb`

**Hafta 3–4 sonunda teslim (rotadan):** Kaggle'dan bir tablo veri setinde uçtan uca proje: EDA → scikit-learn ile regresyon + sınıflandırma → precision/recall/F1/ROC-AUC ile değerlendirme.

---

## Büyük resim: şimdiye kadar ne yaptık, şimdi ne yapıyoruz?

| Hafta | Ne yaptık | Benzetme |
|---|---|---|
| 1 | Veriyi **inceledik** (kim kurtuldu?) | Fotoğraflara bakmak |
| 2 | Verinin **matematiğini** öğrendik (vektör, matris, PCA) | Fotoğraf makinesinin nasıl çalıştığını öğrenmek |
| **3–4** | Veriden **öğrenen bir model** kuruyoruz | Fotoğraflara bakıp kendi kendine "bu kedi, bu köpek" demeyi öğrenen bir program |

---

## 1. Makine öğrenmesi nedir?

**Klasik programlama:** Kuralları **sen** yazarsın, bilgisayar uygular.
```
if cinsiyet == "kadın": tahmin = "kurtuldu"
```

**Makine öğrenmesi:** Bilgisayara **örnekleri** verirsin (yolcular + kim kurtuldu), kuralları **kendisi bulur**.
```
model.fit(yolcular, sonuclar)   # "Bu örneklere bak, kuralı kendin çıkar"
```

**Denetimli öğrenme (supervised learning):** Örneklerin cevapları belli (kurtuldu/kurtulamadı). Model cevaplı örneklerden öğrenir. Bu hafta yaptığımız bu.

İki türü var:
- **Sınıflandırma (classification):** Cevap bir kategori → "kurtuldu mu, kurtulmadı mı?"
- **Regresyon (regression):** Cevap bir sayı → "bu evin fiyatı kaç TL?"

---

## 2. Eğitim ve test verisi — en önemli kural

**Benzetme:** Sınava çalışırken çözdüğün soruların aynısı sınavda çıkarsa, 100 alman bir şey kanıtlamaz — belki sadece **ezberledin**. Gerçekten öğrenip öğrenmediğini, **hiç görmediğin sorularla** anlarsın.

Model için de aynısı:
- **Eğitim verisi (train, %80):** Modelin çalıştığı sorular.
- **Test verisi (test, %20):** Sınav. Model bunları **hiç görmez**, sonda notunu buradan alır.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

> **Altın kural:** Modelin başarısını **asla** eğitim verisiyle ölçme. Her zaman test verisiyle ölç.

---

## 3. Baseline — "en aptal tahmin" ile kıyasla

Model %80 doğru dedi — bu iyi mi? Bilmek için **en basit tahminle** kıyaslarız.

Titanic'te yolcuların ~%62'si öldü. Hiç düşünmeden **"herkes öldü"** desen bile **%62 doğru** olursun. Modelin bundan iyi değilse hiçbir şey öğrenmemiş demektir.

---

## 4. Karar ağacı (Decision Tree)

**Benzetme:** "20 soru" oyunu. Model, yolcuyu en iyi ayıran soruları sırayla soruyor:
```
Kadın mı?
├── Hayır (erkek) → 3.5 yaşından küçük mü?
│     ├── Evet → büyük ihtimalle kurtuldu   (çocuk!)
│     └── Hayır → büyük ihtimalle öldü
└── Evet (kadın) → 3. sınıf mı?
      ├── Hayır → büyük ihtimalle kurtuldu
      └── Evet → yarı yarıya
```
Model bu soruları **kendisi buldu** — bizim Hafta 1'de keşfettiğimiz "önce kadınlar ve çocuklar" kuralının aynısı.

**Artısı:** Okunabilir. Modelin neden o kararı verdiğini görebilirsin.

---

## 5. Lojistik regresyon (Logistic Regression)

**Benzetme:** Her bilgiye bir **puan** veriliyor, puanlar toplanıyor, toplam yüksekse "kurtuldu" deniyor.
```
skor = 1.3 × (kadın mı) − 0.9 × (sınıf) − 0.5 × (yaş) + ...
```
- **Artı puan:** kurtulma şansını artırıyor (kadın olmak)
- **Eksi puan:** azaltıyor (yüksek sınıf numarası, ileri yaş)

Bu aslında Hafta 2'deki **nokta çarpımı**: bilgiler × ağırlıklar, topla. Sinir ağlarının en küçük yapı taşı da tam olarak bu.

---

## 6. Ezberleme (Overfitting)

Ağaca **çok fazla soru** sordurursan eğitim verisini ezberler:
- Eğitim doğruluğu → %95 (harika görünüyor!)
- Test doğruluğu → %78 (aslında daha kötü)

**Benzetme:** Cevap anahtarını ezberleyen öğrenci. Eski soruları hepsini bilir, yeni soruda çuvallar.

> **Kural:** Eğitim ve test başarısı arasında büyük fark varsa model **ezberliyor**. Daha basit bir model seç.

---

## 7. Kaynaklar
1. **[DeepLearning.AI — Machine Learning Specialization](https://www.deeplearning.ai/courses/machine-learning-specialization/)** (Andrew Ng) — 1. kurs, 1–3. haftalar: regresyon, sınıflandırma. Alanın en çok önerilen giriş dersi. Coursera'da ücretsiz "audit" ile izlenebilir, Türkçe altyazı var.
2. **Türkçe video (Murat Karakaya Akademi):** [Dengesiz Veri Kümelerinde Başarım Ölçütleri](https://www.youtube.com/playlist?list=PLQflnv_s49v_MRG1wQK8nWO_wDMRMNTQH) (3 video) — Hafta 4'teki precision/recall/ROC konusu için.
3. *(İsteğe bağlı, derinleşmek için)* [Stanford CS229](https://cs229.stanford.edu/) ders notları.

## 8. SQL (ek — rotada yok, haftada 1–2 saat)
Hafta 3'ten itibaren paralel: Titanic verisini bir SQLite veritabanına koyup Hafta 1 sorularını SQL ile cevaplamak, sonra [Kaggle — Intro to SQL](https://www.kaggle.com/learn/intro-to-sql).

## 9. Durum
**Hafta 3**
- [ ] Notebook: ilk model (veri hazırlığı → train/test → baseline → karar ağacı → lojistik regresyon → ezberleme → kendi tahminin)
- [ ] Andrew Ng ML Specialization — 1. kurs, 1. hafta
- [ ] SQL — 1. ders

**Hafta 4**
- [ ] Değerlendirme ölçütleri: precision, recall, F1, ROC-AUC
- [ ] Regresyon (sayı tahmini) örneği
- [ ] Kaggle projesi — uçtan uca (**teslim**)
- [ ] SQL — 2. ders

## Sıradaki adım
Ay 2: Derin Öğrenme Temelleri
