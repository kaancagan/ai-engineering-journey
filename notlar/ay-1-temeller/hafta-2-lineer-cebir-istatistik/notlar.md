# Hafta 2 — Lineer Cebir & İstatistik

**Bu haftanın amacı tek cümleyle:** Yapay zekâ modellerinin içinde dönen matematiğin *dilini* öğrenmek. Formül ezberlemek değil — "bu işlem veride ne anlama geliyor?" sorusuna cevap verebilmek.

**Hafta sonunda teslim:** PCA algoritmasını sadece NumPy ile sıfırdan yazmak (Bölüm 4).

**Notebook:** `kod/ay-1/hafta-2/hafta-2-alistirmalar.ipynb`

---

## Büyük resim: neden matematik?

Hafta 1'de şunu gördük: yapay zekâ = sayılarla yapılan çok sayıda hesap. Bu hafta o hesapların **ne olduğunu** öğreniyoruz. Sadece 4 fikir var ve hepsi ileride sürekli karşına çıkacak:

| Fikir | Veride ne demek | İleride nerede çıkacak |
|---|---|---|
| **Vektör** | Bir şeyi sayılarla tarif etmek (bir yolcu, bir kelime, bir resim) | Embedding'ler, RAG (Ay 3–4) |
| **Matris çarpımı** | Bir sürü veriyi aynı anda dönüştürmek | Sinir ağının her katmanı (Ay 2) |
| **Ortalama / sapma / korelasyon** | Verinin nasıl dağıldığını özetlemek | Veri hazırlama, model değerlendirme |
| **PCA** | Çok sütunlu veriyi az sütuna sıkıştırmak | Görselleştirme, gürültü azaltma |

---

## 1. Vektör — bir şeyi sayılarla tarif etmek

### Neden?
Bilgisayar "yolcu" ya da "kelime" bilmez, sadece sayı bilir. Bir şeyi modele vermek için onu bir **sayı listesine** çevirmemiz gerekir. Bu listeye **vektör** denir.

```python
# Titanic'ten bir yolcu: [yaş, bilet ücreti, sınıf]
yolcu_a = np.array([22, 7.25, 3])
yolcu_b = np.array([38, 71.28, 1])
```

Her yolcu artık 3 boyutlu uzayda bir **nokta**. "İki yolcu birbirine benziyor mu?" sorusu, "iki nokta birbirine yakın mı?" sorusuna dönüşüyor.

### İki temel işlem

**Uzaklık** — iki nokta arası mesafe (cetvelle ölçmek gibi):
```python
np.linalg.norm(yolcu_a - yolcu_b)
```

**Nokta çarpımı (dot product)** — karşılıklı elemanları çarp, topla:
```python
a @ b      # = a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
```
Nokta çarpımı iki vektörün **ne kadar aynı yöne baktığını** ölçer. Bunu vektörlerin uzunluğuna bölersek **kosinüs benzerliği** çıkar: 1 = aynı yön, 0 = alakasız, −1 = zıt yön.

> **İleride:** ChatGPT gibi modeller her kelimeyi yüzlerce boyutlu bir vektöre çevirir. "kral" ile "kraliçe" vektörlerinin kosinüs benzerliği yüksektir, "kral" ile "muz" düşüktür. Ay 4'teki RAG sistemi tam olarak bu benzerlikle "soruya en yakın dokümanı" bulacak.

---

## 2. Matris — bir sürü vektör bir arada

### Neden?
Tek yolcu bir vektörse, 891 yolcu **891 satırlık bir matris** olur. Yani Titanic tablosu aslında bir matris. Pandas DataFrame'in altında NumPy matrisi yatar.

```
         yaş   ücret  sınıf
yolcu 1 [ 22    7.25    3 ]
yolcu 2 [ 38   71.28    1 ]     ← şekli (891, 3)
...
```

### Matris çarpımı — yapay zekânın en önemli işlemi

`X @ W` şunu yapar: X'in **her satırı** ile W'nin **her sütununun** nokta çarpımını alır.

```
X: (891, 3)   @   W: (3, 2)   =   sonuç: (891, 2)
   891 yolcu       3 özellik→2 yeni      891 yolcu, her biri 2 yeni sayı
```

**Kural:** İçteki boyutlar eşit olmalı `(891, 3) @ (3, 2)` → dıştakiler sonucu verir `(891, 2)`.

Bu ne demek? W bir **dönüştürme tarifi**: "her yolcunun 3 özelliğini al, şu ağırlıklarla karıştırıp 2 yeni sayı üret." Ve bunu 891 yolcuya **tek işlemde** uyguluyor (Hafta 1'deki vektörleştirme!).

> **İleride:** Bir sinir ağı katmanı = `X @ W + b`. Bu kadar. "Modeli eğitmek" = doğru W'yi bulmak. GPT gibi modeller bu çarpımı milyarlarca kez yapıyor; GPU'lar da tam olarak matris çarpımında hızlı oldukları için kullanılıyor.

---

## 3. İstatistik — veriyi özetlemek

### Neden?
891 sayıya tek tek bakamazsın. Birkaç sayıyla "veri nasıl?" sorusunu cevaplamak gerekir. Hafta 1'de `df.describe()` bunu yapıyordu — şimdi o sayıların ne anlama geldiğini öğreniyoruz.

| Kavram | Soru | NumPy |
|---|---|---|
| **Ortalama (mean)** | Veri nerede toplanıyor? | `x.mean()` |
| **Standart sapma (std)** | Ortalamadan ne kadar uzağa dağılıyor? | `x.std()` |
| **Varyans** | Std'nin karesi (PCA'da bu kullanılır) | `x.var()` |
| **Medyan** | Ortadaki değer — uç değerlerden etkilenmez | `np.median(x)` |

**Örnek:** Titanic'te bilet ücreti ortalaması ~32, ama medyanı ~14. Neden bu kadar farklı? Çünkü birkaç kişi 500 sterlin ödemiş ve ortalamayı yukarı çekiyor. **Uç değer varsa medyana bak.**

### Normal dağılım (çan eğrisi)
Birçok doğal ölçüm (boy, sınav notu, ölçüm hatası) ortalama etrafında simetrik bir çan şeklinde dağılır. Kabaca:
- verinin **~%68**'i ortalamanın ±1 std içinde,
- **~%95**'i ±2 std içinde.

### Standartlaştırma (z-skoru)
Yaş 0–80 arasında, ücret 0–512 arasında. Bunları yan yana koyarsak ücret, sadece sayıları büyük olduğu için baskın çıkar. Çözüm: her sütunu **ortalaması 0, std'si 1** olacak şekilde ölçekle:

```python
z = (x - x.mean()) / x.std()
```
Artık "bu yolcu yaşça ortalamadan 1.5 std yukarıda" gibi **karşılaştırılabilir** bir dil konuşuyoruz. PCA'dan önce bu adım şart.

### Korelasyon — iki sütun birlikte mi hareket ediyor?
−1 ile +1 arası bir sayı:
- **+1'e yakın:** biri artınca diğeri de artıyor
- **0'a yakın:** ilişki yok
- **−1'e yakın:** biri artınca diğeri azalıyor

```python
df[["survived", "pclass", "age", "fare"]].corr()
```
Örneğin `pclass` ile `fare` arasında güçlü **negatif** korelasyon beklersin (sınıf numarası büyüdükçe = daha ucuz bilet).

> **Dikkat:** Korelasyon, sebep-sonuç demek değildir. Pahalı bilet almak seni kurtarmadı — pahalı bilet alanlar üst katta kalıyordu.

---

## 4. PCA — haftanın teslim edilecek işi

### Neden?
Gerçek veride onlarca, yüzlerce sütun olur. İnsan gözü en fazla 2–3 boyut görebilir. **PCA (Principal Component Analysis — Temel Bileşen Analizi)**, veriyi en az bilgi kaybıyla daha az sütuna sıkıştırır.

**Sezgi:** Bir kalabalığın fotoğrafını çekeceksin. Hangi açıdan çekersen insanlar birbirinden en iyi ayrılır? PCA, verinin **en çok yayıldığı yönü** bulur (1. bileşen), sonra ona dik olan ikinci en çok yayıldığı yönü (2. bileşen)... Sonra veriyi bu yönlerden "fotoğraflar".

### Algoritma — 4 adım (hepsi bu haftanın konuları!)

| Adım | Ne yapıyoruz | Hangi konu |
|---|---|---|
| 1 | Her sütunu standartlaştır | İstatistik (Bölüm 3) |
| 2 | Kovaryans matrisini hesapla — hangi sütunlar birlikte değişiyor? | İstatistik + matris |
| 3 | Kovaryans matrisinin **özvektörlerini** bul — bunlar "en çok yayılan yönler" | Lineer cebir |
| 4 | Veriyi en önemli 2 yöne izdüşür: `X @ W` | Matris çarpımı (Bölüm 2) |

**Özvektör ne?** Bir matrisin "doğal eksenleri". Kovaryans matrisi için özvektörler veri bulutunun uzandığı yönleri, **özdeğerler** de o yönde ne kadar yayılım (varyans) olduğunu söyler. Büyük özdeğer = önemli yön. Hesabı NumPy yapar: `np.linalg.eigh(...)`. Görsel sezgi için 3Blue1Brown'un "Eigenvectors and eigenvalues" videosu (bölüm 14) şart.

### Ne elde edeceğiz?
Titanic yolcularını 5–6 sayısal özellikten **2 boyuta** indirip bir nokta grafiği çizeceğiz, noktaları kurtulan/kurtulamayan diye boyayacağız. İki grup grafikte ayrışıyor mu? Ayrışıyorsa, bu özellikler hayatta kalmayı tahmin etmeye yetiyor demektir — Hafta 3–4'teki modelin habercisi.

---

## 5. Kaynaklar (bu sırayla)
1. **[3Blue1Brown — Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)** — Bölüm 1, 3, 4, 9 ve 14'ü izle (vektör, matris = dönüşüm, matris çarpımı, nokta çarpımı, özvektörler). Her biri ~10 dk. **En önemlisi bu.**
2. **[StatQuest](https://www.youtube.com/@statquest)** — "Mean, Variance and Standard Deviation", "The Normal Distribution", "Correlation" ve **"PCA Step-by-Step"** videoları.
3. **Türkçe video (Murat Karakaya Akademi):** [Kanal Tanıtım](https://www.youtube.com/watch?v=pWVN9W7shOs) + [Matriks Çarpımından Conv2D Katmanına](https://www.youtube.com/watch?v=F-SzUTvNOmc) (sadece ilk kısmı — matris çarpımı). Tüm izleme sırası: masaüstündeki `Murat Karakaya Akademi - Izleme Sirasi.html`.
4. *(İsteğe bağlı, derinleşmek için)* [Mathematics for ML — Imperial College](https://www.coursera.org/specializations/mathematics-machine-learning) — ücretsiz "audit" modunda izlenebilir.

## 6. Durum
- [ ] 3Blue1Brown bölümleri izlendi
- [x] Alıştırma 1 — Vektörler ve benzerlik
- [x] Alıştırma 2 — Matris çarpımı (döngü vs `@`)
- [x] Alıştırma 3 — Titanic üzerinde istatistik + korelasyon
- [x] Alıştırma 4 — PCA sıfırdan (**teslim**) — kontrol hücresi: True

## 7. Hafta 2 sonuçları (19–30 Ekim 2026)

- **Vektörler:** kral↔kraliçe 0.997, kral↔muz 0.07. Ham uzaklıkta büyük sayılı sütun (ücret) her şeyi ezer → standartlaştırma şart.
- **Matris çarpımı:** elle yazılan döngü ile `@` aynı sonuç; NumPy binlerce kat hızlı.
- **Ücret:** ortalama 32.2, medyan 14.45, en büyük 512 → sağa çarpık; uç değer varsa medyan.
- **Korelasyon:** pclass↔fare −0.55 (zenginlik), sibsp↔parch +0.41 (aile), survived↔pclass −0.34.
- **PCA (teslim):** 714 yolcu × 6 özellik → 2 bileşen. İlk 2 bileşen varyansın **%58.7**'sini koruyor (özellikler birbirini az tekrar ediyor).
  - **1. bileşen ≈ "zengin + kadın + aileli"** (fare +0.59, pclass −0.47, sex +0.40) → kurtulanları kısmen ayırıyor: solda çoğu kurtulamadı, sağda çoğu kurtuldu.
  - **2. bileşen ≈ "genç + kalabalık aile"** (age −0.58, pclass/sibsp +0.47) → ayırmıyor.
  - PCA, cevabı görmeden Hafta 1'deki bulguyu (1. sınıf kadınlar en çok kurtuldu) yeniden buldu.
  - Görmek için %59 yeterli; model için yetmez → Hafta 3'te 6 özelliğin hepsi kullanılacak.

## Sıradaki adım
Hafta 3–4: Klasik Makine Öğrenmesi → `../hafta-3-4-klasik-ml/`
