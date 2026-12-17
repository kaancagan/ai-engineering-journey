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

## 10. Hafta 4 — Oturum 4: Regresyon (sayı tahmini)

Notebook: `kod/ay-1/hafta-4/hafta-4-oturum-4-regresyon.ipynb` — California konut verisi (`fetch_california_housing`, 20.640 mahalle, 1990 sayımı). Hedef: medyan ev değeri, birim **100.000 $**. Bölme `random_state=42`, `stratify` **yok** (sürekli sayıda sınıf yok).

**Ana fikir:** Makine aynı (veri → bölme → model → değerlendirme). Değişen şey **hatayı ölçme**: sayıda "doğru/yanlış" yok, "ne kadar ıskaladım?" var.

### 10.1 Veri: tavandaki kule (sansürlü veri)
- Histogramın sağında 5.0'da bir kule var: **965 mahalle tam `5.00001`** (en sık değer; ikincisi 122 kez). Hemen solunda (4.9–5.0) sadece 40 mahalle.
- Sayımda 500.000 $ üstü her ev "500.001" yazılmış → gerçek değer **bilinmiyor**. 🏥 150 kg'da duran tartı.
- Sonuç: model 2 milyonluk eve "5" deyince veri "tam bildin" der; "7" deyince hata sayar.
- **Kural:** Histogramda tek başına fırlayan çubuk → önce veri toplama sürecinden şüphelen (tavan, "bilinmiyor" kodu, 0/999).

### 10.2 Aptal model: `DummyRegressor`
Hiçbir sütuna bakmaz, herkese **eğitim ortalamasını** söyler (2.072 ≈ 207.000 $). "Herkes öldü" modelinin sayı versiyonu. İşi: **cetvel** — her modeli buna göre ölçeriz.

### 10.3 MAE ve RMSE
`hata = gerçek − tahmin`. Düz ortalama artı/eksiyi götürür → işareti yok et:

```python
mae  = np.mean(np.abs(hata))           # ortalama mutlak hata
rmse = np.sqrt(np.mean(hata ** 2))     # kare → ortala → kök
```

| Ölçüt | Ne sorar? | Büyük hataya |
|---|---|---|
| **MAE** | "Tipik olarak ne kadar ıskalıyorum?" | Normal davranır |
| **RMSE** | "Büyük hatalar var mı?" | **Şişirir** (3 kat hata → 9 kat ceza) |

- İkisi de hedefle **aynı birimde**. RMSE ≥ MAE her zaman; fark büyükse birkaç ev çok kötü tahmin ediliyor.
- Aptal: MAE **0.906** (~91 bin $), RMSE **1.145**. RMSE'yi şişiren: ortalamadan uzak pahalı evler, özellikle kule (5 − 2.07 = 2.93 → karesi 8.6; ortalamaya yakın evde 0.07 → karesi 0.005).
- 🎯 Dart: MAE = okların merkeze ortalama uzaklığı; RMSE = duvara saplanan oku ağır cezalandıran hakem.

### 10.4 Doğrusal regresyon (`LinearRegression`)
Lojistik regresyonun aynısı, **son adım yok**: skor olasılığa çevrilmez, skorun kendisi tahmin.
```
fiyat = sabit + w1 × MedInc + ... + w8 × Longitude      # nokta çarpımı: X · w + b
```
- Sonuç: MAE **0.533** (~53 bin $), RMSE **0.746** → aptala göre hata %41 azaldı.
- **Kanıt:** `ev.values @ dogrusal.coef_ + dogrusal.intercept_` == `predict` (0.7191). Modelin bütün "zekâsı" 8 ağırlık + 1 sabit. (Ay 2: bir nöron = tam bu hesap.)
- **Ağırlık okuma:** "Bu sütun 1 artarsa, diğerleri sabitken tahmin ne kadar değişir?"
  - `MedInc` +0.449 → gelir 10 bin $ artınca fiyat ~45 bin $ artar.
  - `Latitude` −0.42, `Longitude` −0.43 → kuzeye/iç bölgeye gittikçe ucuzlar (pahalı evler güneybatı sahilinde).
  - `AveRooms` −, `AveBedrms` + → iki sütun birlikte hareket ediyor; ağırlıklar tek başına okunmaz.
  - `Population` ≈ 0 → önemsiz demek değil; ağırlığın büyüklüğü **birime** bağlı.
- **Sabit −37** saçma görünür ama "her şey 0" (ekvator, Londra) gerçekte yok. Konum katkılarını (~−15 ve ~+52) dengeleyen düzeltme terimi.
- **Neden önce doğrusal?** Sütunlara bakan en basit model (merdiven: aptal → basit → karmaşık), okunabilir, Ay 2'nin temeli.

### 10.5 R² — aptaldan ne kadar iyiyim?
```python
r2 = 1 - np.sum((y_test - tahmin) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
```
"Aptalın hatasının ne kadarını yok ettim?" Birimden bağımsız not.

| R² | Anlamı |
|---|---|
| 1 | Kusursuz |
| 0 | Aptal kadar |
| < 0 | Aptaldan kötü |

- Doğrusal: **0.576** → hataların %58'i gitti, %42'si duruyor.
- Aptalın R²'si **−0.000**, tam 0 değil: aptal **eğitim** ortalamasını (2.072) söylüyor, formül **test** ortalamasını kullanıyor.
- AUC'deki "0.5 = yazı tura" ile aynı mantık: tabana göre not.

### 10.6 Gerçek vs tahmin grafiği
Köşegen = kusursuz. Üstü = fazla tahmin, altı = az tahmin.
- ✅ Bulut köşegeni izliyor → eğilimi öğrenmiş.
- ⚠️ Bulut köşegenden **yatık**: ucuzu pahalı, pahalıyı ucuz sanıyor (tahminleri ortaya topluyor) → sistematik hata.
- ⚠️ Gerçek = 5'te **dikey çizgi**: kule; aynı "gerçek" için tahminler 1–7 arası.
- ❌ **Eksi** tahmin (−1.01) ve **11.5**: doğrusal modelin alt/üst sınırı yok. 11.5'lik mahalle: hane başına 132 oda, 34 yatak odası, 36 kişi (Lake Tahoe civarı, tatil evleri) → 34 × 0.783 = tek başına +26.7.

### 10.7 Karar ağacı ile regresyon (`DecisionTreeRegressor`)
Aynı sorular, yaprakta **ortalama fiyat**. Bu yüzden tahminleri hep gerçek fiyatlar arasında kalır (eksi ya da 11.5 diyemez).

| Derinlik | Eğitim R² | Test R² | Fark | Yaprak |
|---|---|---|---|---|
| 2 | 0.452 | 0.424 | 0.03 | 4 |
| 4 | 0.589 | 0.554 | 0.04 | 16 |
| **8** | 0.760 | **0.678** | 0.08 | 243 |
| 12 | 0.899 | 0.670 | 0.23 | 2.051 |
| sınırsız | **1.000** | 0.616 | 0.38 | 15.870 |
| *Doğrusal* | *0.613* | *0.576* | *0.04* | — |

- Derinlik 2 → en fazla **4 farklı fiyat** (yaprak sayısı) → az öğrenme (underfitting).
- Sınırsız → 15.870 yaprak / 16.512 eğitim evi: neredeyse her eve bir yaprak → **ezberleme**.
- **Fark sütunu:** küçük + iki not düşük = az öğreniyor; küçük + iyi = kıvamında; büyük = ezberliyor.
- Ağaç neden doğrusalı geçti: haritayı kutulara bölebiliyor (SF, LA'da ani zıplamalar), düz çizgi bunu yapamıyor.

### 10.8 Cross-validation (`KFold(shuffle=True)`)
Veri **coğrafi sırayla** dizili → karıştırmadan bölersen her parça ayrı bölge olur. Adil karşılaştırma için:
```python
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cross_val_score(model, X, y, cv=kf, scoring="r2")
```

| Model | CV R² |
|---|---|
| Doğrusal | 0.601 ± 0.017 |
| Ağaç 4 | 0.573 ± 0.015 |
| Ağaç 6 | 0.642 ± 0.013 |
| Ağaç 8 | 0.684 ± 0.009 |
| **Ağaç 10** | **0.692 ± 0.012** |
| Ağaç 12 | 0.678 ± 0.010 |
| Ağaç sınırsız | 0.614 ± 0.005 |

- Bu kez sıralama **tersine dönmedi** (Oturum 3'ün aksine): ağaç gerçekten daha iyi.
- ± küçük (Titanic'te ~0.03): 20.640 satır → ölçüm kararlı.
- 8 vs 10: fark 0.008 < std → **berabere** → basit olanı (8) seç.
- Az öğrenme → kıvam → ezberleme eğrisi CV'de de aynı.

### 10.9 Bonus — karıştırmasaydık (`shuffle=False`)

| | Karıştırınca | Karıştırmadan | Parçalar (karıştırmadan) |
|---|---|---|---|
| Doğrusal | 0.601 ± 0.017 | 0.553 ± 0.062 | 0.55 · 0.47 · 0.55 · 0.54 · 0.66 |
| Ağaç 10 | **0.692** ± 0.012 | 0.472 ± **0.111** | 0.37 · 0.49 · 0.61 · 0.32 · 0.57 |

Parçalar: 1 = Kuzey California, 2–3 = Los Angeles, 4 = LA'nın doğusu (iç bölge), 5 = SF Körfezi / San Jose.
- Sıralama **tersine döndü**. Ağaç **yerleri ezberliyor** ("bu kutu pahalı") → görmediği bölgede çöküyor (parça 4: 0.32). Doğrusalın "gelir ↑ fiyat ↑" kuralı her bölgede kabaca geçerli.
- **Kural:** CV, modelin gerçekte karşılaşacağı durumu taklit etmeli. "Bildiğim bölgede yeni ev" → karıştır. "Yeni bölge / gelecek zaman" → karıştırma (ya da gruplara/zamana göre böl). Kaggle projesinde sor: veri zamana/yere göre sıralı mı?

### 10.10 Özet: sınıflandırma vs regresyon

| | Sınıflandırma (Titanic) | Regresyon (California) |
|---|---|---|
| Cevap | Kategori (0/1) | Sayı |
| Aptal model | En sık sınıf (`DummyClassifier`) | Ortalama (`DummyRegressor`) |
| Basit model | Lojistik regresyon | Doğrusal regresyon |
| Ağaç yaprağı | Çoğunluk sınıfı / oran | Ortalama değer |
| Ölçütler | Doğruluk, precision, recall, F1, AUC | MAE, RMSE, R² |
| Tabana göre not | AUC 0.5 = yazı tura | R² 0 = aptal |
| `stratify` | Evet | Hayır |

### 10.11 Terimler — English ↔ Türkçe

| English | Türkçe | Tek cümle |
|---|---|---|
| Regression | Regresyon (sayı tahmini) | Cevabı bir sayı olan tahmin problemi. |
| Target | Hedef | Tahmin etmeye çalıştığımız sütun (`y`). |
| Feature | Özellik / sütun | Modelin baktığı bilgiler (`X`). |
| Baseline / Dummy model | Taban / aptal model | Hiçbir şeye bakmadan ortalamayı söyleyen kıyas modeli. |
| Error / Residual | Hata / artık | Gerçek − tahmin. |
| Mean Absolute Error (MAE) | Ortalama mutlak hata | Hataların mutlak değerinin ortalaması. |
| Mean Squared Error (MSE) | Ortalama kare hata | Hataların karesinin ortalaması (birimi kare). |
| Root Mean Squared Error (RMSE) | Ortalama kare hatanın kökü | MSE'nin karekökü; büyük hatayı ağır cezalandırır. |
| Coefficient of determination (R²) | Belirlilik katsayısı | Aptalın hatasının ne kadarını yok ettiğin. |
| Linear regression | Doğrusal regresyon | Ağırlıklar × sütunlar + sabit = tahmin. |
| Coefficient / Weight | Katsayı / ağırlık | Sütun 1 artınca tahminin ne kadar değiştiği. |
| Intercept / Bias | Sabit (kesişim) | Her şey 0'ken tahmin; düzeltme terimi. |
| Dot product | Nokta çarpımı | Eleman eleman çarp, topla (`@`). |
| Decision tree regressor | Karar ağacı (regresyon) | Yaprağında ortalama değer söyleyen ağaç. |
| Leaf | Yaprak | Ağacın son kutusu; bir tahmin değeri. |
| Underfitting | Az öğrenme | Model çok basit; eğitimde de testte de kötü. |
| Overfitting | Ezberleme | Eğitimde mükemmel, testte kötü. |
| Cross-validation (CV) | Çapraz doğrulama | Veriyi k parçaya bölüp her parçayı bir kez test yapmak. |
| Fold | Parça (katman) | CV'deki her bir bölüm. |
| Shuffle | Karıştırma | Bölmeden önce satırların sırasını rastgele yapmak. |
| Censored / Top-coded data | Sansürlü / tavanlı veri | Belli bir değerin üstü tek sayıya yığılmış veri. |
| Outlier | Aykırı değer | Diğerlerinden çok farklı nokta (ör. 132 odalı hane). |
| Systematic error | Sistematik hata | Hep aynı yöne kayan hata (ucuzu pahalı sanmak). |
| Predicted vs actual plot | Gerçek–tahmin grafiği | Köşegen = kusursuz tahmin. |

> **Kural:** Regresyonda her modeli **aptal modelle** kıyasla, **MAE + RMSE + R²**'ye birlikte bak, **gerçek–tahmin grafiğini** mutlaka çiz, CV'yi **gerçek kullanımı taklit edecek** şekilde kur.

---

## 11. Kaggle Projesi — Öğrenci Başarısı (teslim)

**Klasör (2026-12-17'den beri):** `projects/student-performance/` — iş başvuruları için **İngilizce** portföy projesi: `notebooks/01_eda` … `04_threshold_and_insights`, `data/`, `figures/`, `README.md`. SQLite veritabanı (`data/students.db`) 1. notebook tarafından oluşturulur.
- Aşağıdaki tablodaki Türkçe ders notebook'ları (`kod/ay-1/hafta-4/kaggle-proje/`) repodan kaldırıldı, **git geçmişinde** duruyor: Oturum 1–3 → commit `62a4c04`, Oturum 4 → commit `bbc1a2d` (`git show bbc1a2d:kod/ay-1/hafta-4/kaggle-proje/kaggle-oturum-4-rapor.ipynb`).

**Veri seçimi (2026-12-10):** *Student Performance* (Kaggle / UCI, `student-por.csv`). Portekiz'de 2 lisede Portekizce dersi alan **649 öğrenci, 33 sütun**, eksik değer yok. Notlar 0–20, **10+ geçer**. Seçilme nedeni: aynı veriden hem regresyon hem sınıflandırma doğal olarak çıkıyor; Titanic ve California'dan farklı.
- ⚠️ Dosya **noktalı virgülle** ayrılmış → `pd.read_csv(..., sep=";")`.
- Bonus: `student-mat.csv` (matematik, 395 öğrenci). Ortak öğrenci no yok, 13 sütunla eşleştirilir (JOIN → 382 öğrenci).

**Problem (senaryo):** Okul müdürü, **yıl başında** kayıt bilgileriyle:
1. **Regresyon:** yıl sonu notu `G3` kaç olur?
2. **Sınıflandırma:** kim kalacak (`G3 < 10`)? → erken destek.

**Projenin en büyük tuzağı — veri sızıntısı (data leakage):** `G1`, `G2` (1. ve 2. dönem notları) G3 ile çok güçlü ilişkili ama **yıl başında elde yok**. Gerçek kullanımda olmayan bir bilgiyi eğitimde vermek = modelin kopya çekmesi: testte parlar, gerçekte çöker. Oturum 2'de G1/G2'li ve G1/G2'siz sonuçları karşılaştıracağız.

**Plan:**
| Oturum | Konu | Notebook | Durum |
|---|---|---|---|
| 1 | Problem tanımı, SQL'e yükleme, EDA | `kaggle-oturum-1-eda.ipynb` | ✅ Bitti (2026-12-11) — Alıştırma 5 yarım (`sex` ve `ORDER BY` eksik) |
| 2 | Regresyon: one-hot encoding, aptal model, doğrusal, ağaç, CV, kararlar | `kaggle-oturum-2-regresyon.ipynb`, `kaggle-oturum-2-bolum-2.ipynb` | ✅ Bitti (2026-12-14) |
| 3 | Sınıflandırma: precision/recall/F1/ROC-AUC, eşik seçimi | `kaggle-oturum-3-siniflandirma.ipynb` | ✅ Bitti (2026-12-16) |
| 4 | Dürüst eşik kontrolü (CV), grafikler, müdüre mesaj, README, İngilizce portföy | `kaggle-oturum-4-rapor.ipynb` → `projects/student-performance/` | ✅ Bitti (2026-12-17) |

### 11.1 Oturum 1 bulguları (EDA)

**Genel:** 649 öğrenci, ortalama G3 11.91, **%84.6 geçiyor**. Herkese "geçer" diyen aptal model → doğruluk %84.6 ama recall %0. Sınıflar dengesiz → sınıflandırmada **recall + ROC-AUC**.

| Grup | Öğrenci | Ort. not | Geçme % |
|---|---|---|---|
| `failures` = 0 / 1 / 2 / 3 | 549 / 70 / 16 / 14 | 12.51 / 8.64 / 8.81 / 8.07 | 90.7 / 54.3 / 50.0 / 35.7 |
| `higher` no / yes | 69 / 580 | 8.80 / 12.28 | 52.2 / 88.4 |
| `school` GP / MS | 423 / 226 | 12.58 / 10.65 | 92.4 / 69.9 |
| `studytime` 1 / 2 / 3 / 4 | 212 / 305 / 97 / 35 | 10.84 / 12.09 / 13.23 / 13.06 | 76.4 / 86.6 / 92.8 / 94.3 |

- **Asıl kopuş `failures` 0 → 1.** 2 ve 3 kez kalan gruplar küçük (16, 14); 2'nin 1'den yüksek çıkması gürültü.
- **`higher`:** ilişki, sebep değil (*correlation is not causation*): "istemeyenler daha sık kalıyor" denir, "istemek notu yükseltir" denmez.
- **G3 = 0 olan 15 öğrenci:** G1 4–11, `absences` 0, 14'ü MS → gerçek not değil, büyük ihtimalle **okulu bırakmışlar**; 0 = "kayıt yok" (California'daki 500 bin $ duvarı gibi). Regresyonda büyük hata, sınıflandırmada sorun yok. Bu 15 öğrenci çıkarılınca `absences`–G3 korelasyonu −0.09 → **−0.20**: bozuk kayıtlar gerçek ilişkiyi gizliyor.
- **Korelasyon (G3 ile):** G2 0.92, G1 0.83, studytime 0.25, Medu 0.24, Fedu 0.21 · failures −0.39, Dalc −0.20, Walc −0.18. Grafik sadece sayısal sütunları gösterir (`school`, `higher` yok) → SQL tablolarıyla birlikte oku.
- **Karar — veri sızıntısı:** G1, G2 yıl başında yok → **çıkarılacak**. Sızıntı tahmin anına bağlı (1. dönem sonunda tahmin → G1 serbest). `absences` da yıl boyunca biriktiği için sızıntı adayı → Oturum 2'de karar.
- **Kategorik:** 17 metin sütunu; 13'ü iki değerli (0/1), 4'ü çok değerli (`Mjob`, `Fjob` 5; `reason` 4; `guardian` 3). 0, 1, 2… diye kodlamak tek katsayı → sahte sıra ve eşit aralık. Çözüm **one-hot encoding** (Oturum 2).

**SQL'de yaptığım hatalar:** yazılış sırası (`FROM`'u `SELECT`'ten önce yazmak); `select higher count(*)` (virgül yok → `count` takma ad sayılır, hata `(` yanında çıkar); "en az 50" için `< 50`; `ORDER BY`'ı unutmak (GROUP BY sıralamayı garanti etmez).

**Oturum 2 için açık kararlar:** G3 = 0 öğrenciler (bırak / çıkar / ayrı soru), `absences` (sızıntı mı?), one-hot encoding.

### 11.2 Oturum 2, Bölüm 1 — One-hot encoding ve sızıntının bedeli

**One-hot encoding** (`pd.get_dummies(..., dtype=int, drop_first=True)`): her kategori için ayrı 0/1 sütunu → her kategori **kendi katsayısını** alır, sahte sıra yok.
- **`drop_first=True` neden?** Hız için değil. 5 meslek sütununun toplamı her satırda 1 = modelin **sabitiyle** (intercept) aynı bilgi → aynı bilgi iki kez girer (*multicollinearity*), katsayılar anlamsızlaşır. Tahminler bozulmaz ama katsayılar yorumlanamaz. Sadece **doğrusal modelde** gerekli; ağaçta fark etmez.
- Atılan sütunun bilgisi kaybolmaz: diğerlerinin **hepsi 0** → atılan kategori (trafik ışığı: kırmızı ve sarı yanmıyorsa yeşil).
- Hangisinin atıldığı **alfabetik** (`at_home`); tahminleri değiştirmez, sadece **referansı** değiştirir: katsayılar "referansa göre fark" diye okunur (termometre: Celsius / Fahrenheit, sıfır noktası farklı).
- Sütun sayısı: her kategorik sütun **değer sayısı − 1** olur → 32 → **41** (+9). `drop_first=False` ile 58 çıkmıştı.

**Sonuçlar (tek bölme, test 130 öğrenci):**

| Model | Sütun | MAE | R² |
|---|---|---|---|
| Aptal (ortalama) | — | 2.395 | −0.032 |
| Doğrusal — **adil** (G1, G2 yok) | 39 | **2.156** | **0.160** |
| Doğrusal — tam (sızıntı) | 41 | 0.765 | 0.849 |
| Doğrusal — sadece G2 | 1 | 0.731 | 0.869 |

- **Aptal = geçme çizgisi:** MAE'de **altına in**, R²'de **0'ın üstüne çık**. Aptalın R²'si hep ≈ 0; küçük eksi (−0.03) şans: eğitim ortalaması 11.79, test 12.35 (G3 = 0'ların 13'ü eğitimde).
- **Adil model** çizgiyi geçti ama az (2.4 → 2.2 puan). Düşük R² modelin kötülüğü değil, **bilginin azlığı**: zekâ, heves, öğretmen, sınav günü kayıt formunda yok. İnsan davranışı ev fiyatından zor.
- **Sızıntının bedeli:** G1, G2 verilince R² 0.16 → 0.85. **Tek sütun (G2)** 41 sütundan iyi → model "G3 ≈ G2" kopyalıyor; G1'in bilgisi zaten G2'de, diğer 40 sütun bir şey katmıyor. ⚠️ **Sonuç fazla iyiyse önce sızıntı ara.** Müdüre **adil** model gider.
- **Yaşanan hata:** adil modeli yanlışlıkla `adil.fit(X_tam, df["G3"])` ile eğittim → hem G1/G2 hem **test öğrencilerinin cevapları** girdi, R² 0.874 çıktı. "Fazla iyi" sonuç sızıntıyı ele verdi.

**Katsayılar (adil model, not puanı):** `higher_yes` **+1.7**, `Mjob_health` +1.0 (ev hanımına göre), `studytime` +0.4 · `schoolsup_yes` **−1.6**, `failures` **−1.5**, `school_MS` −1.4.
- EDA ile uyuşuyor → mantık kontrolü geçti. **R² "ne kadar iyi?", katsayılar "ne öğrendi?"** sorusunu cevaplar.
- **`schoolsup_yes` −1.6 tuzağı:** ek ders notu düşürmüyor; okul ek dersi **zaten zorlanan** öğrencilere veriyor (ok ters yönde, *reverse causality*). Hastane örneği. Tahmin için işe yarar, "ek dersi kaldır" kararı için değil.

### 11.3 Oturum 2, Bölüm 2 — Ağaç, cross-validation, kararlar
*(Sütunlar: G1, G2 yok; CV = 5 parça, karıştırarak.)*

**Sınırsız ağaç (`max_depth=None`):** eğitim R² **1.0**, test **−0.38** → **ezberleme**. Durmadan soru sorup her kutuda tek öğrenci bırakıyor, öğrencileri "ismiyle" ezberliyor. Doğrusal model ezberleyemez (her sütuna tek katsayı → genel kural).

**Cross-validation:** tek bölme = tek maçın skoru, CV = 5 maçın ortalaması.
- Aptal: **−0.01 ± 0.01** (5 parçanın hepsi ≈ 0 → Bölüm 1'deki eksi R² şanstı)
- Doğrusal: **0.25 ± 0.09**, 5 parça **0.14–0.36** → Bölüm 1'deki 0.16 şanssızdı. Rapora **CV ortalaması (±)** yazılır.

**`max_depth` = üst üste en fazla soru sayısı:**

| Derinlik | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| CV R² | 0.17 | **0.19** | 0.12 | 0.04 | −0.04 | −0.08 | −0.19 | −0.33 |

- Derinleştikçe hem kötüleşiyor hem kararsızlaşıyor (± 0.04 → 0.26). En iyi ağaç bile doğrusalı (0.25) **geçemiyor**: az veri (649) + etkiler **toplanarak** çalışıyor. California'da (20.640 mahalle, haritada ani zıplamalar) ağaç kazanmıştı.

**G3 = 0 kararı:** çıkarınca R² **0.25 → 0.29**. Hile değil, iki ayrı soru: regresyonda ("okulda kalan kaç alır?") **çıkar**, 0 = "kayıt yok" (yarışı bırakan koşucuya "0 saniye" yazılmaz); sınıflandırmada ("kim kalacak?") **tut**, en riskli öğrenciler bunlar. Raporda açıkça yaz: çıkarmak değil **saklamak** hile olur.

**`absences` kararı:** varken 0.291, yokken 0.276 → katkı çok küçük → **çıkar** (küçük kazanç için sızıntı riskine değmez).
- Yaptığım hata: `X[X["absences"] == 0]` **satır** seçer (öğrenci); `X.drop(columns=["absences"])` **sütun** siler (bilgi). İstenen ikincisiydi.

**Kararlar (Oturum 3 bunlarla başlıyor):**

| Soru | Karar |
|---|---|
| G1, G2 | Çıkar (sızıntı) |
| Doğrusal / ağaç | **Doğrusal** |
| Rapor edilecek sayı | CV ortalaması ± |
| G3 = 0 | Regresyonda çıkar, sınıflandırmada tut |
| `absences` | Çıkar |

**Regresyon son sonuç:** doğrusal, sıfırsız, `absences` yok → CV **R² 0.28 ± 0.04**, **MAE ≈ 1.8 puan** (aynı öğrencilerde aptal ≈ 2.2). Az ama dürüst.

### 11.4 Oturum 3 — Sınıflandırma: kim kalacak?
*(Hedef: **1 = kaldı** (G3 < 10), 100/649 = %15.4. Sütunlar: G1, G2, `absences` yok; G3 = 0 öğrenciler **var**. 38 sütun.)*

- **`stratify=y`:** eğitim ve testte kalan oranı aynı (test: 20/130 = %15.4). Torbadan top çekme: %15 kırmızıysa avuçta da %15 olsun. Az görülen sınıfta şart.
- **Aptal ("herkes geçer"):** doğruluk **%84.6**, recall **%0** (0/20). Duman dedektörü hiç ötmüyor → "%85 doğru" ama yangınların hiçbirini bulmuyor.
- **Lojistik regresyon:** evet/hayır sorusu için; her öğrenciye **kalma olasılığı** (0–1) verir, varsayılan kural **≥ 0.5 → kalır**. Tek bölme: doğruluk %83.1 (aptaldan düşük!), recall **%10** (2/20). CM: TN 106, FP 4, FN 18, TP 2.
- **ROC-AUC (CV, StratifiedKFold):** aptal 0.50 · **lojistik 0.78 ± 0.06** · ağaç d2 0.75 · d3 0.79 ± 0.03 · d5 0.74 · sınırsız 0.67. AUC = sıralama kalitesi (kalan ile geçenden kalana daha yüksek risk veriyor mu?), **eşikten bağımsız**. Lojistik ≈ ağaç d3 (fark ± içinde) → **basit ve açıklanabilir olan: lojistik**.
- ⭐ **İyi AUC + kötü recall = model kötü değil, eşik yanlış yerde.** Kalanlar listenin üstünde ama risk puanları 0.5'e ulaşmıyor (testte sadece 6 öğrenci ≥ 0.5).

**Eşik tablosu (test, 20 kalan / 130):**

| Eşik | Çağrılan | Bulunan (TP) | Kaçırılan (FN) | Boşuna (FP) | Recall | Precision |
|---|---|---|---|---|---|---|
| 0.5 | 6 | 2 | 18 | 4 | %10 | %33 |
| 0.3 | 13 | 4 | 16 | 9 | %20 | %31 |
| 0.2 | 25 | 9 | 11 | 16 | %45 | %36 |
| **0.15** | **33** | **11** | **9** | **22** | **%55** | **%33** |
| 0.1 | 46 | 15 | 5 | 31 | %75 | %33 |

- Eşik düştükçe bulunan ↑, boşuna çağrılan ↑; isabet hep ~%33.
- **Karar: 0.15** (öğretmen azsa 0.2). Kaçırmak (kalma / okulu bırakma) boşuna etütten pahalı. Eşik bir **iş kararı**.
- ⚠️ Eşik test setine bakılarak seçildi → biraz iyimser; raporda "yaklaşık %55". Doğrusu eşiği de CV ile seçmek.

**Kararlar:** ölçüt **recall + ROC-AUC** · model **lojistik** · eşik **0.15**.
**Sınıflandırma son sonuç:** CV AUC **0.78 ± 0.06**; eşik 0.15'te 20 kalandan **11**'i bulunuyor, **33** öğrenci etüde çağrılıyor.

### 11.5 Oturum 4 — Dürüst eşik ve teslim

**`cross_val_predict(..., method="predict_proba")[:, 1]`:** veriyi 5 parçaya böler, her parçayı **onu hiç görmemiş** bir modelle puanlar → **649 öğrencinin hepsi** dürüst bir risk puanı alır (130 değil). `[:, 1]` = kalma olasılığı. AUC 0.774 (Oturum 3 ile aynı → sıralama değişmedi, kontrol edilen **eşik**).

**Eşik tablosu (649 öğrenci, 100 kalan):**

| Eşik | Çağrılan | Çağrılan % | Bulunan | Boşuna | Recall |
|---|---|---|---|---|---|
| 0.5 | 53 | 8 | 27 | 26 | %27 |
| 0.3 | 101 | 16 | 43 | 58 | %43 |
| 0.2 | 157 | 24 | 61 | 96 | %61 |
| **0.15** | **193** | **30** | **70** | **123** | **%70** |
| 0.1 | 258 | 40 | 77 | 181 | %77 |

- **Sürpriz:** Oturum 3'teki %55 **kötümsermiş** → %70. Sebep iyimserlik değil **az örnek**: testte 20 kalan vardı, her biri recall'u 5 puan oynatıyordu. Küçük test seti **iki yöne de** yanıltabilir.
- **Karar: 0.15 kaldı (kırılma noktası).** 0.2 → 0.15: bulunan her öğrenci için **3** kişi boşuna (+9 / +27). 0.15 → 0.1: **8** kişi boşuna (+7 / +58).
- Hata: `savefig` **`show`'dan önce** gelmeli (`show` grafiği temizler). İkinci grafik ilk denemede çalıştırılmadığı için dosya oluşmamıştı.

**Risk sürücüleri (lojistik, tüm veri):** `school_MS` +1.5, `failures` +1.0 (kalma başına), `higher_yes` −1.2. `paid_yes` +0.5 → ters nedensellik (`schoolsup` gibi). `Fjob_*`, `guardian_mother` küçük gruplar → gürültü.

**Müdüre mesaj dili:** teknik kelime yok → "her 10 kalacaktan 7'si", "çağrılan her 3 öğrenciden 1'i gerçekten risk altında", "kimin riskli olduğunu söyler, nedenini değil".

**Teslim:** proje İngilizceye çevrildi ve `projects/student-performance/` altına taşındı (iş başvuruları için). Eklenenler: sınırlamalar (az veri, aynı veride eşik seçimi, **adalet**: `sex`, `address` modelde → gruplara göre hata oranı kontrol edilmeli).

| English | Türkçe | Tek cümle |
|---|---|---|
| Exploratory Data Analysis (EDA) | Keşifsel veri analizi | Model kurmadan önce veriyi tanımak: dağılımlar, gruplar, tuhaflıklar. |
| Data leakage | Veri sızıntısı | Gerçek kullanımda olmayan bilginin eğitime karışması. |
| Correlation | Korelasyon | İki sütunun birlikte artıp azalma derecesi (−1 ile +1 arası). |
| Categorical feature | Kategorik özellik | Değeri sayı değil kategori olan sütun (`GP`/`MS`). |
| One-hot encoding | Tek-sıcak kodlama | Her kategori için ayrı 0/1 sütunu açmak. |
| Delimiter / Separator | Ayırıcı | CSV'de sütunları ayıran karakter (`,` veya `;`). |
| Dummy variable | Gösterge (kukla) değişken | One-hot'un ürettiği 0/1 sütunu. |
| Reference category | Referans kategori | `drop_first` ile atılan, diğerlerinin kıyaslandığı kategori. |
| Multicollinearity | Çoklu doğrusal bağlantı | Bir sütunun diğerlerinden hesaplanabilmesi; katsayıları anlamsızlaştırır. |
| Intercept | Sabit | Her şey 0'ken tahmin; "hep 1 olan gizli sütunun" katsayısı. |
| Reverse causality | Ters nedensellik | Okun ters yönde olması (düşük not → ek ders). |
| Max depth | En fazla derinlik | Ağacın üst üste sorabileceği en fazla soru sayısı. |
| Mask / Boolean filter | Maske / mantıksal filtre | Her satır için True/False listesi; `X[maske]` True olanları alır. |
| Stratify | Tabakalı bölme | Eğitim ve testte sınıf oranını aynı tutmak. |
| Predicted probability | Tahmin edilen olasılık | `predict_proba`: her örneğin "1" olma olasılığı. |
| Decision threshold | Karar eşiği | Olasılığın kaçtan büyüğüne "1" diyeceğimiz çizgi (varsayılan 0.5). |
| Out-of-fold prediction | Kat dışı tahmin | Her örneğin, onu görmemiş bir CV modelinden aldığı tahmin (`cross_val_predict`). |
| Elbow | Kırılma noktası | Bir adım ötesinde kazancın birden pahalılaştığı nokta. |

---

## 12. Kaynaklar
1. **[DeepLearning.AI — Machine Learning Specialization](https://www.deeplearning.ai/courses/machine-learning-specialization/)** (Andrew Ng) — 1. kurs, 1–3. haftalar: regresyon, sınıflandırma. Alanın en çok önerilen giriş dersi. Coursera'da ücretsiz "audit" ile izlenebilir, Türkçe altyazı var.
2. **Türkçe video (Murat Karakaya Akademi):** [Dengesiz Veri Kümelerinde Başarım Ölçütleri](https://www.youtube.com/playlist?list=PLQflnv_s49v_MRG1wQK8nWO_wDMRMNTQH) (3 video) — Hafta 4'teki precision/recall/ROC konusu için.
3. *(İsteğe bağlı, derinleşmek için)* [Stanford CS229](https://cs229.stanford.edu/) ders notları.

## 13. SQL (ek — rotada yok, haftada 1–2 saat)
Hafta 3'ten itibaren paralel: Titanic verisini bir SQLite veritabanına koyup Hafta 1 sorularını SQL ile cevaplamak, sonra [Kaggle — Intro to SQL](https://www.kaggle.com/learn/intro-to-sql).

## 14. Durum
**Hafta 3**
- [ ] Notebook: ilk model (veri hazırlığı → train/test → baseline → karar ağacı → lojistik regresyon → ezberleme → kendi tahminin)
- [ ] Andrew Ng ML Specialization — 1. kurs, 1. hafta
- [ ] SQL — 1. ders

**Hafta 4**
- [x] Oturum 1 — cross-validation ve derinlik seçimi (`kod/ay-1/hafta-4/hafta-4-degerlendirme.ipynb`)
- [x] Oturum 2 — confusion matrix, precision, recall, F1 (`kod/ay-1/hafta-4/hafta-4-oturum-2-metrikler.ipynb`)
- [x] Oturum 3 — eşik değeri, ROC eğrisi, AUC (`kod/ay-1/hafta-4/hafta-4-oturum-3-esik-roc.ipynb`) — bonus (`TunedThresholdClassifierCV`) yapılmadı
- [x] Oturum 4 — regresyon: MAE, RMSE, R², doğrusal regresyon, ağaç, CV (`kod/ay-1/hafta-4/hafta-4-oturum-4-regresyon.ipynb`)
- [x] Kaggle projesi — uçtan uca (**teslim**) — veri: Student Performance; Oturum 1 (EDA) ✅ 2026-12-11 (`kod/ay-1/hafta-4/kaggle-proje/kaggle-oturum-1-eda.ipynb`), Oturum 2 (regresyon) ✅ 2026-12-14, Oturum 3 (sınıflandırma) ✅ 2026-12-16 (`kaggle-oturum-3-siniflandirma.ipynb`), Oturum 4 (eşik + teslim) ✅ 2026-12-17 → **`projects/student-performance/`** (İngilizce portföy) — bkz. bölüm 11
- [ ] SQL — 2. ders

## Sıradaki adım
Ay 2: Derin Öğrenme Temelleri
