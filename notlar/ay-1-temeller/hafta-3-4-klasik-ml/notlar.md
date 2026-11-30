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

## 7. Hafta 4 — Oturum 1: Modeli doğru ölçmek (Cross-validation)

Notebook: `kod/ay-1/hafta-4/hafta-4-degerlendirme.ipynb`

### 7.1 Doğruluk (accuracy) nedir — ne değildir
- **Doğruluk = doğru tahmin sayısı / test yolcu sayısı.** %83.8 → 179 yolcudan ~150'si doğru tahmin edildi.
- Yaşayanların oranı **değil** (o ~%38). Doğru tahmin = yaşayana "yaşadı" + ölene "öldü" demek.
- Kıyas noktası 0 değil, **baseline %61.5** (herkese "öldü" diyen model).

### 7.2 Tek bölme şanslı olabilir
`train_test_split` **bir kez çağrılırsa = bir bölme.** `random_state` hangi 179 yolcunun teste gideceğini belirleyen "kura tohumu".

| `random_state` | 42 | 0 | 1 | 2 | 3 | 60 |
|---|---|---|---|---|---|---|
| Test doğruluğu | **%84.9** | %81.6 | %83.8 | %84.4 | %83.2 | %83.8 |

Model aynı, sadece kura değişti → skor ~3 puan oynadı. 1 yolcu ≈ %0.56, yani 3 puan ≈ **6 yolcu**. %84.9 şanslı bir kuraydı.

> **Kural:** Tek bölmeden çıkan sayı modelin değil, o bölmenin notudur.

### 7.3 Cross-validation (`cross_val_score`)
```python
skorlar = cross_val_score(agac, X, y, cv=5)   # tüm X, y verilir — bölmeyi kendisi yapar
```
- `cv=5` → veriyi **5 parçaya (fold)** böl, 5 tur dön. Her turda 1 parça test, 4 parça eğitim → her yolcu **tam 1 kez** testte.
- Model `.fit()` olmadan verilir; eğitimi her turda fonksiyon kendisi yapar.
- Sınıflandırmada bölme otomatik **stratified** (her parçada yaşayan/ölen oranı korunur).
- `cv=5` ≈ `test_size=0.2`, ama 1 yerine 5 farklı %20.

Sonuç (derinlik 4): `[83.8, 82.0, 83.1, 78.7, 83.7]` → **ortalama %82.3, std %1.9**. Gerçek not %84.9 değil, **%82.3**.

**Çok bölmek** modeli iyileştirmez, **ölçümü** iyileştirir. Bedeli: k kat eğitim süresi. Pratikte 5 ya da 10 yeterli. Son model, ayar seçildikten sonra **tüm veriyle** bir kez eğitilir.

### 7.4 Oynama = standart sapma (std)
Skorlar ortalamanın etrafında ne kadar dağınık? Çoğu skor **ortalama ± std** aralığına düşer (burada ~%80.4–84.2).
```
Model A: [82, 83, 82, 82, 83] → ort %82.4, std %0.5  → istikrarlı
Model B: [90, 75, 88, 72, 87] → ort %82.4, std %7.2  → kumar
```
> İki modelin farkı std'den küçükse, fark büyük ihtimalle **şans**.

### 7.5 `max_depth` — ağaç en fazla kaç soru sorabilir
Derinlik d → en fazla 2^d yaprak (4 → 16). CV ile seçim:

| Derinlik | 2 | 3 | **4** | 5 | 6 | 8 | None |
|---|---|---|---|---|---|---|---|
| Ortalama | %78.0 | %81.4 | **%82.3** | %81.7 | %82.2 | %80.9 | %78.2 |
| Oynama | 2.6 | 2.0 | **1.9** | 2.4 | 1.8 | 2.6 | **4.0** |

- **2 → underfitting:** kaba kurallar, önemli desenleri kaçırır.
- **4–6 → tatlı nokta:** farklar std içinde, pratikte eşit.
- **8 / None → overfitting:** ezberler; skor düşer, oynama %4'e çıkar (güvenilmez).
- **Seçim: 4.** En yüksek ortalama + düşük oynama; 6 ile eşit ama daha **basit**. Skorlar eşitse basit model seçilir.

> **Kural:** Model ayarı tahminle değil, **cross-validation ile ölçerek** seçilir.

**Not:** Oturum 5'teki "`CASE WHEN` ile %81.0 → %84.9" artışı tek bölmeyle ölçülmüştü; gerçek katkıyı görmek için iki model de CV ile karşılaştırılmalı.

---

## 8. Hafta 4 — Oturum 2: Doğruluk yeterli mi? (Confusion matrix, precision, recall, F1)

Notebook: `kod/ay-1/hafta-4/hafta-4-oturum-2-metrikler.ipynb` — aynı tek bölme (`random_state=42`), derinlik 4.

### 8.1 Modelin üç metodu
| Metot | Ne yapar | Döndürür |
|---|---|---|
| `.fit(X_train, y_train)` | eğitir | modelin kendisi |
| `.predict(X_test)` | her yolcuya 0/1 der | `[0 0 1 0 1 ...]` |
| `.score(X_test, y_test)` | `predict` + doğruluk | tek sayı (0.849) |

`X_test` = sorular, `y_test` = cevap anahtarı, `tahmin` = öğrencinin cevapları. Metrikler **cevapları** karşılaştırır: `confusion_matrix(y_test, tahmin)` — `X_test` değil.

### 8.2 Confusion matrix (karışıklık matrisi)
|  | Tahmin: öldü (N) | Tahmin: yaşadı (P) | Toplam |
|---|---|---|---|
| **Gerçek: öldü** | **TN = 101** ✅ | **FP = 9** ❌ yanlış alarm | 110 |
| **Gerçek: yaşadı** | **FN = 18** ❌ kaçırılan | **TP = 51** ✅ | 69 |
| **Model dedi** | 119 | 60 | 179 |

- **Okuma:** 2. harf = model ne dedi (P/N), 1. harf = doğru muydu (T/F). FN = "öldü dedi, yanlıştı" → kaçırılan yaşayan.
- **Satırlar = gerçek, sütunlar = tahmin.** Köşegen = doğrular.
- Doğruluk matrisin içinde: (TN + TP) / toplam = 152 / 179 = %84.9 → `.score()` ile aynı.
- 🔥 Yangın alarmı: FP = yanlış alarm (can sıkıcı), FN = yangını kaçırmak (tehlikeli). **İki hata eşit derecede kötü değil.**

### 8.3 Bulgu: model "öldü" demeye yatkın
- FN (18) = 2 × FP (9). Gerçekte 110 kişi öldü, model **119** kişiye "öldü" dedi.
- Kaçırılan 18 yaşayanın **16'sı erkek** (1. sınıf 8, 2. sınıf 2, 3. sınıf 6), 2'si 3. sınıf kadın.
- **Neden:** Erkeklerin sadece %19'u yaşadı → "erkekse öldü" kuralı çoğunlukla doğru, bedeli yaşayan erkekleri kaçırmak. Karışık yapraklarda (3. sınıf kadın: %50) çoğunluk kazanır.

> **Kural:** Veride azınlık olan sınıf, model tarafından kaçırılmaya yatkındır (kanser hastaları, dolandırıcılar, arızalı ürünler).

### 8.4 Baseline ve `DummyClassifier`
- **Baseline** = kavram: geçilmesi gereken basit referans (herkese "öldü" %61.5, "kadınsa yaşadı" ~%79, önceki model %81...).
- **`DummyClassifier(strategy="most_frequent")`** = özelliklere hiç bakmayan baseline'ı üreten araç. Gerçek model gibi `fit/predict/score` var → diğer araçlara aynı şekilde verilir.
- Matrisi: `[[110, 0], [69, 0]]` → doğruluk %61.5 ama **TP = 0**, tek yaşayanı bile bulamadı.
- ☀️ Çöldeki tahminci: her gün "güneşli" diyen %82 tutturur ama yağmuru hiç bilemez.

> **Kural:** Doğruluk işe yaramaz bir modeli gizleyebilir. %1 hasta varsa "herkes sağlıklı" = %99 doğruluk, 0 hasta bulundu.

### 8.5 Recall, precision, F1
| Ölçüt | Soru | Formül | Payda | Ağaç |
|---|---|---|---|---|
| **Recall** (duyarlılık) | Gerçek yaşayanların kaçını buldum? | TP / (TP + FN) | alt satır | 51/69 = **%73.9** |
| **Precision** (kesinlik) | "Yaşadı" dediklerimin kaçı doğru? | TP / (TP + FP) | sağ sütun | 51/60 = **%85.0** |
| **F1** | İkisi birden iyi mi? | 2·P·R / (P + R) | — | **%79.1** |

- 🐟 **Balık ağı:** recall = göldeki balıkların kaçını yakaladım, precision = ağdakilerin kaçı balık (ayakkabı değil). Ağı büyüt → recall ↑, precision ↓.
- Ağaç precision > recall → **temkinli**: "yaşadı" demeden emin olmak istiyor, bedeli kaçırmak.
- **F1 = harmonik ortalama** → düşük olana çekilir (P %100, R %1 → normal ort. %50.5, F1 %2). Zincir en zayıf halkası kadar sağlam.
- **İsim:** "F" tarihsel bir isim (E ölçüsünden sonra), anlamı yok. "1" = β = 1, precision ve recall eşit ağırlık. F2 → recall daha önemli, F0.5 → precision daha önemli (`fbeta_score`).
- scikit-learn: `precision_score`, `recall_score`, `f1_score` — elle hesapla aynı sonuç. `zero_division=0`: aptal model hiç "yaşadı" demediği için 0/0 → hata yerine 0.

| | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| Ağaç | %84.9 | %85.0 | %73.9 | %79.1 |
| Aptal | %61.5 | %0 | %0 | %0 |

### 8.6 scikit-learn
Python'un klasik ML kütüphanesi (`sklearn`). Algoritmayı yazmak yerine problemi çözmeye odaklanırsın. Her model aynı API: `fit / predict / score`. İsimlendirme: ölçüt + `_score`. Derin öğrenme için (Ay 2) PyTorch.

> **Kural:** Doğruluk yetmez — her zaman confusion matrix, precision ve recall'a da bak.

**Hangisi ne zaman önemli?** Kaçırmak pahalıysa → **recall** (kanser taraması, kurtarma, dolandırıcılık). Yanlış alarm pahalıysa → **precision** (spam filtresi, mahkeme kararı).

---

## 9. Hafta 4 — Oturum 3: Eşik değeri ve ROC-AUC

Notebook: `kod/ay-1/hafta-4/hafta-4-oturum-3-esik-roc.ipynb` — aynı bölme (`random_state=42`), derinlik 4.

### 9.1 `predict_proba` — modelin gizli olasılıkları
- Model sadece 0/1 demez, her yolcu için `[P(öldü), P(yaşadı)]` hesaplar (satır toplamı 1). `olasiliklar[:, 1]` → yaşadı sütunu.
- 🎓 `predict` = geçti/kaldı listesi, `predict_proba` = gerçek notlar. 49 alan da 5 alan da "kaldı" görünür.
- Oturum 2'de kaçırılan 6. yolcu: **0.33** (kararsız, eşik düşse kurtulur). 3. yolcu: **0.11** (model çok emin yanıldı).
- **Ağacın olasılıkları kaba:** 179 yolcu → sadece **12 farklı değer** (`np.unique`). Her değer bir yaprak: 0.108 = "eğitimde bu yaprağa düşenlerin %10.8'i yaşadı". 0.378 ile 0.655 arasında yolcu yok → eşik 0.4/0.5/0.6 aynı sonucu verir. Lojistik regresyon her yolcuya farklı puan verir.

### 9.2 Eşik (threshold)
**Olasılığı karara çeviren çizgi:** olasılık > eşik → 1, değilse → 0.
```python
tahmin = (olasilik > esik).astype(int)
```
- `predict` = `predict_proba` + eşik **0.5** (kanıt: `(olasilik > 0.5) == predict` → `True`).
- `predict`'in eşik parametresi yok; içeride "hangi sınıf daha olası?" diye bakar, 2 sınıfta bu = 0.5. Eşiği değiştirmek için `predict_proba` + kendi eşiğin.
- 🌡️ Aynı termometre (37.8), farklı çizgi (38 mi, 37.5 mi?) → farklı karar.

| Eşik | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|
| 0.1 | %41.1 | **%97.1** | %57.8 | 96 | **2** |
| 0.2 | %71.2 | %82.6 | %76.5 | 23 | 12 |
| 0.35 | %75.3 | %79.7 | %77.5 | 18 | 14 |
| 0.5 | %85.0 | %73.9 | **%79.1** | 9 | 18 |
| 0.7 | %94.6 | %50.7 | %66.0 | 2 | 34 |
| 0.9 | **%94.7** | %26.1 | %40.9 | **1** | 51 |

- Eşik ↓ → recall ↑, precision ↓. Eşik ↑ → tersi. **FP ve FN aynı anda azalmaz.**
- 🚤 **Kurtarma ekibi:** FN = bir insan ölür, FP = boş tur → **0.1** (69 yaşayandan 67'si bulunur). Bot kısıtlıysa 0.2. 0.5 en iyi F1'i verse de 18 kişiyi kaçırır.

> **Kural:** En iyi skor ≠ en doğru karar. Eşiği veri değil, **hataların bedeli** belirler.

### 9.3 ROC eğrisi
ROC = *Receiver Operating Characteristic* (II. Dünya Savaşı radarları). **Her eşik = bir nokta:**
- **Y ekseni — TPR** = TP / tüm yaşayanlar (69) = **recall** → yukarı iyi
- **X ekseni — FPR** = FP / tüm ölenler (110) → sola iyi
- Eşik 0.5 → (9/110, 51/69) = (0.08, 0.74). Eşik düştükçe eğri üzerinde sağa-yukarı kayılır.
- **Sol üst köşe** = mükemmel, **köşegen** = yazı tura. Ağacın eğrisi basamaklı (12 olasılık).
- `roc_curve(y_test, olasilik)` — tahmin değil **olasılık** verilir, eşikleri kendisi dener.

### 9.4 AUC — eğri altındaki alan
*Area Under the Curve.* ROC eğrisini tek sayıya özetler. 1.0 = mükemmel, 0.5 = yazı tura.

**Anlamı — sıralama testi:** Rastgele 1 yaşayan + 1 ölen seç. Model yaşayana daha yüksek puan verdi mi? Doğru sıralanan çiftlerin oranı = AUC.

Örnek: yaşayanlar 0.9, 0.6, 0.3 — ölenler 0.5, 0.2, 0.1 → 9 çift, 8'i doğru (sadece 0.3 < 0.5) → **AUC = 8/9 = 0.89**.
```
 0.1  0.2  0.3  0.5  0.6  0.9
 🔴   🔴   🟢   🔴   🟢   🟢     mükemmel: 🔴🔴🔴 | 🟢🟢🟢
```

| Model (tek bölme) | AUC | Doğruluk |
|---|---|---|
| Ağaç | 0.879 | %84.9 |
| Lojistik | 0.867 | %80.4 |
| Aptal | **0.500** | %61.5 |

**Faydası:**
1. **Eşikten bağımsız** → modelleri eşik seçmeden karşılaştırırsın.
2. İki kararı ayırır: **AUC → hangi model?**, **eşik → nerede keseyim?** (iş kuralı / maliyet).
3. Aptal modeli yakalar: doğruluk %61.5 "idare eder" der, AUC 0.5 "işe yaramaz" der.
4. Sektör standardı: kredi skorlama, sağlık, churn, Kaggle.

Kaba yorum: 0.9+ çok iyi, **0.8–0.9 iyi**, 0.7–0.8 fena değil, 0.5–0.7 zayıf.

### 9.5 Cross-validation + AUC
```python
cross_val_score(model, X, y, cv=5, scoring="roc_auc")   # scoring: fonksiyon adı - "_score"
```
- **AUC eşik şansını, CV bölme şansını** ortadan kaldırır → geriye modellerin gerçek farkı kalır.

| | Tek bölme AUC | CV AUC | CV doğruluk |
|---|---|---|---|
| Ağaç | **0.879** | 0.850 ± 0.031 | **%82.3** |
| Lojistik | 0.867 | **0.861 ± 0.018** | %80.4 |

- **Sıralama tersine döndü:** ağacın 0.879'u şanslı bölmeydi (Oturum 1'deki %84.9 gibi).
- Fark 0.011 < std → pratikte **berabere**. Lojistik daha **istikrarlı** (std neredeyse yarısı).
- **Doğruluk vs AUC neden farklı?** Doğruluk sadece 0.5 çizgisine bakar, AUC sıralamaya. Ağaç 12 kaba grup yapar (aynı yapraktakiler sıralanamaz), lojistik her yolcuya farklı puan verir. Eşik değiştirilecekse lojistik biraz daha iyi seçim.

> **Kural:** Modelleri **AUC + CV** ile karşılaştır, eşiği **hataların bedeliyle** seç.

### 9.6 Bonus — `TunedThresholdClassifierCV` (otomatik eşik)
CV + her turda 100 eşik dener + ortalamaya göre en iyisini seçer + tüm eğitim verisiyle yeniden eğitir.
- `scoring="f1"` → eşik **0.566**, sonuç 0.5 ile aynı (0.378–0.655 boşluğu) → varsayılan zaten en iyisiymiş.
- Özel maliyet (`make_scorer`), FN = 3 × FP → eşik **0.253**: FN 18 → **12**, FP 9 → 23.
- **Araç eşiği bulur, "en iyi"yi sen tanımlarsın.** İş dünyasında eşik çoğu zaman iş kuralıyla (recall ≥ %95, kapasite, maliyet) belirlenir ve modelden ayrı (config) tutulur; PyTorch/LLM'de de aynı mantık.

---

## 10. Kaynaklar
1. **[DeepLearning.AI — Machine Learning Specialization](https://www.deeplearning.ai/courses/machine-learning-specialization/)** (Andrew Ng) — 1. kurs, 1–3. haftalar: regresyon, sınıflandırma. Alanın en çok önerilen giriş dersi. Coursera'da ücretsiz "audit" ile izlenebilir, Türkçe altyazı var.
2. **Türkçe video (Murat Karakaya Akademi):** [Dengesiz Veri Kümelerinde Başarım Ölçütleri](https://www.youtube.com/playlist?list=PLQflnv_s49v_MRG1wQK8nWO_wDMRMNTQH) (3 video) — Hafta 4'teki precision/recall/ROC konusu için.
3. *(İsteğe bağlı, derinleşmek için)* [Stanford CS229](https://cs229.stanford.edu/) ders notları.

## 11. SQL (ek — rotada yok, haftada 1–2 saat)
Hafta 3'ten itibaren paralel: Titanic verisini bir SQLite veritabanına koyup Hafta 1 sorularını SQL ile cevaplamak, sonra [Kaggle — Intro to SQL](https://www.kaggle.com/learn/intro-to-sql).

## 12. Durum
**Hafta 3**
- [ ] Notebook: ilk model (veri hazırlığı → train/test → baseline → karar ağacı → lojistik regresyon → ezberleme → kendi tahminin)
- [ ] Andrew Ng ML Specialization — 1. kurs, 1. hafta
- [ ] SQL — 1. ders

**Hafta 4**
- [x] Oturum 1 — cross-validation ve derinlik seçimi (`kod/ay-1/hafta-4/hafta-4-degerlendirme.ipynb`)
- [x] Oturum 2 — confusion matrix, precision, recall, F1 (`kod/ay-1/hafta-4/hafta-4-oturum-2-metrikler.ipynb`)
- [x] Oturum 3 — eşik değeri, ROC eğrisi, AUC (`kod/ay-1/hafta-4/hafta-4-oturum-3-esik-roc.ipynb`) — bonus (`TunedThresholdClassifierCV`) yapılmadı
- [ ] Regresyon (sayı tahmini) örneği
- [ ] Kaggle projesi — uçtan uca (**teslim**)
- [ ] SQL — 2. ders

## Sıradaki adım
Ay 2: Derin Öğrenme Temelleri
