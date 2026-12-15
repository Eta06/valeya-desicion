# Karşılaştırma

**[Built with Bilge](https://bilge.gov.tr/license)**

## Genel karar soruları

Her hücrede beklenen eylemi ve seçenek kümesini tam tutturan soru sayısı var. Sorunun gerektirdiği bir üye eksikse kısmi puan yoktur. Aşırı seçimde sınır öncesi küme de karşılaştırılır. Eski sürümlerle karşılaştırma, tekrar kullanılan araştırma soruları üzerinde yapıldı. Bu bir bağımsız liderlik sıralaması veya resmî Artificial Analysis sonucu değildir.

| Sistem | Yoğun, 160 | Karşıt, 120 | Birlikte, 280 | Aktarım, 310 |
| --- | ---: | ---: | ---: | ---: |
| Eski Bilge R346 | 45 | 37 | 82 (%29,29) | 59 |
| B01, R346 üzerine özel eğitim | 48 | 39 | 87 (%31,07) | 63 |
| B02, bu paketteki ağ | 39 | 40 | 79 (%28,21) | 57 |
| Yalnızca yerel ipuçları | 42 | 42 | 84 (%30,00) | 63 |
| **B03, ağ ve ipuçları birlikte** | **40** | **43** | **83 (%29,64)** | **57** |
| Valeya v525 | 113 | 86 | 199 (%71,07) | — |
| Valeya R596 | 113 | 86 | 199 (%71,07) | 166 |
| Valeya R600 | — | — | — | 223 |

**Ne değişti?** 80 kayıt ailesindeki 280 kararın 25’inde B03 eski R346 hatasını düzeltti, 24’ünde daha önce doğru olan kararı bozdu. Fark +0,36 yüzde puanı. Kayıt ailesi düzeyinde 5.000 yeniden örneklemeyle %95 aralık −3,89 ile +4,68 puan. Ayrı aktarım kümesinde B03 iki karar geride kaldı. B01’in eğitim geçmişi ve B02’nin açık materyali farklı olduğu için bu sonuçlar iki eğitim yöntemini tek başına karşılaştırmaz.

| B03 eylemi | Doğru | Beklenen |
| --- | ---: | ---: |
| Bir veya daha çok seçenek | 0 | 120 |
| Hiçbiri | 64 | 80 |
| Eksik bilgi | 19 | 80 |

Bu dağılım uygulama sınırını gösteriyor. Ağ sıradan metinlerde boş kümeyi sık seçiyor. Ayrı aktarım kümesindeki 217 pozitif kümenin hiçbirini tam çıkaramadı. Yerel ipuçları genel 280 sorunun yalnızca 13’ünde bulundu. Serbest metindeki karmaşık koşullarda ve ilgisiz eksik bilgi ifadelerinde hata beklenir.

## Yeniden üretilebilen durum listeleri

[Doğrulama raporu](validation.json) eğitim sırasında kullanılan 800 ayrı örneğin yeniden ölçümüdür. İsimler ve kayıtlar eğitimden ayrılmıştır. Aynı simülasyon kalıpları ve sözcük kaynakları kullanıldığı için bu sonuçlar genel dil anlama düzeyine çevrilemez. B02 turu bu 800 örnek üzerinden seçilmiştir.

| Sistem | Tek, 200 | Çoklu, 200 | Hiçbiri, 200 | Eksik, 200 | Toplam | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B02 | 0 | 14 | 136 | 177 | 327/800 | 0,2043 |
| Yalnızca ipuçları | 173 | 177 | 200 | 200 | 750/800 | 0,0533 |
| B03 | 169 | 147 | 191 | 198 | 705/800 | 0,0679 |

Tek başına ipucu yöntemi izinli eylemler arasında eşit başlangıç puanı kullanır. Beraberlikte en küçük eylem kodunu seçer, bu da bazı boş kümelere avantaj verir. Bu yöntem simülasyonun durum sözlüğünü bilir. Gözlenen artışın büyük bölümü açık biçimde yazılmış durumların işlenmesinden kaynaklanıyor. Brier burada en yüksek olasılıkla seçilen cevabın puanı ile 0/1 doğruluğu arasındaki ortalama karesel farktır.

## Süre ve yöntem

Mac M4 Max’te MPS, önceden yüklenmiş model, sekiz ısınma isteği ve her çağrıda tek soru kullanıldı. Süreye metnin işlenmesi, ağ ve küme çözümü girer. R346 ve B01 aynı sıralı ölçümde sırayla çalıştı. B02 aynı sorulara ayrı bir koşuda yanıt verdi. B03 tarihsel sonuçları, kayıtlı B02 dağılımına alıcıya sunulan aynı ipucu kodunun eklenmesiyle hesaplandı. Bu nedenle B03 için ayrı uçtan uca hız iddiası yoktur.

| Medyan / p95, ms | Yoğun | Karşıt | Aktarım |
| --- | ---: | ---: | ---: |
| R346 | 57,86 / 118,77 | 62,48 / 126,29 | 59,59 / 125,50 |
| B01 | 58,21 / 119,24 | 63,54 / 123,53 | 59,65 / 125,77 |
| B02 | 58,66 / 121,04 | 61,25 / 125,92 | 59,65 / 124,31 |

Tarihsel özel soru dosyalarıyla eski model ağırlıkları dağıtıma dahil değildir. [Toplu sonuçlar](benchmarks.json) ham soruları içermez. Genel tablodaki uzun çizgi bu raporda ilgili koşu için ölçüm verilmediği anlamına gelir. Valeya okuyucuları farklı mimari ve eğitim kaynaklarına sahiptir. Farklı cihazlar ve farklı veri kümeleri için bu süreleri kullanmayın.

## Kendi verinizle kontrol

Beş hazır örnek için `python compare.py --offline` komutunu kullanın. Her soru için ağın ve birleşik modelin doğru olup olmadığını gösterir. Aşağıdaki gibi bir UTF-8 JSON dizisini `ornekler.json` olarak kaydedip `python compare.py --offline --cases ornekler.json` ile çalıştırabilirsiniz.

```json
[
  {
    "request": {
      "text": "Şimdi\nMavi: Kapalı | Sarı: Açık",
      "question": "Hangi kapı açık?",
      "options": [{"id": "M", "label": "Mavi"}, {"id": "S", "label": "Sarı"}]
    },
    "expected": {"status": "selected", "selected_ids": ["S"]}
  }
]
```

Beklenen durum `none_of_the_above` veya `needs_clarification` ise kimlik dizisi boş kalır. `constraint_conflict` için `supported_ids_before_cap` verilir. Kod, kimlik sırası değişse de kümeyi karşılaştırır. Tek örneğin süresi sağlıklı bir hız karşılaştırması yapmaya yetmez.
