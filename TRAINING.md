# Eğitim tarifi

**[Built with Bilge](https://bilge.gov.tr/license)**

## İki bileşenin sınırı

1. **B02 ağı.** Temel [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/tree/fe3d333f21dca7dc28d62bffc9d9a8660f2efd16) ağırlıklarına yeni bir karar katmanı bağlandı. İki yönlü dikkat altında her seçenek için metin ve menüden yedi konum, bir de konum özellikleri okunur. Model adayların üyelik durumlarından ve cevap büyüklüğünden bütün izin verilen kümelerin puanlarını çıkarır. 0 boş küme, 1–255 üye bitleri, 256 ek bilgi isteğidir. 256. karar ayrı bir güven kapısıyla puanlanır. Aday sayısı sekizi aşamaz.
2. **B03 birleşimi.** Aynı ağırlıklar ve ayrıca `evidence.json`. Yerel ifadeler adayın yer aldığı kısa bölümde aranır. Önceki ve şimdiki durum başlıklarını ayıran, çelişen veya çok adaylı bölümlerde çekimser kalan bir yöntem kullanılır. `concepts.py` ve `evidence.py` elle yazılmış dil ipuçlarını ve eşleştirmeyi içerir. İpucu başına durum sayımları yalnızca 6.400 eğitim sorusundan çıkarılır. Bir eklenerek yumuşatılan olabilirlikler, en yüksek puanlı duruma göre en çok 32 kat oranla sınırlandırılır. İpucu bulunmayan seçenekler için düzeltme sıfırdır. Bu adımda sinir ağının parametreleri yeniden değiştirilmez.

## Kaynak ve ayrım

[Kaynaklar ve lisanslar](ATTRIBUTION.md) belgesindeki metin parçaları yeni bir durum simülasyonunda kullanıldı. Yalnızca MASSIVE eğitim bölümü kullanıldı. İsimler normalize edilip özete göre ikiye ayrıldı. Eğitim ve doğrulamada aynı normalize edilmiş ad yoktur. Her dilde toplam 320 eğitim ve 40 doğrulama sorusu vardır. Her bölümde tek seçenek, birden çok seçenek, boş küme ve eksik bilgi eşit sayıdadır. Eski durum bulunan 3.157 eğitim kaydında iki bölümün sırası değişebilir. Üretilen güncel durum satırları tersine okunup etiketler doğrulanır.

| Yereller | Dil kodları |
| --- | --- |
| Türkçe, İngilizce, İspanyolca, Almanca, Fransızca | tr-TR, en-US, es-ES, de-DE, fr-FR |
| İtalyanca, Portekizce, Rusça, Endonezce, Çince | it-IT, pt-PT, ru-RU, id-ID, zh-CN |
| Japonca, Korece, Hollandaca, Lehçe, İsveççe | ja-JP, ko-KR, nl-NL, pl-PL, sv-SE |
| Fince, Yunanca, Farsça, Macarca, İzlandaca | fi-FI, el-GR, fa-IR, hu-HU, is-IS |

Bu liste simülasyonun kapsamını gösterir. Gündelik metindeki başarı dile ve ifade biçimine bağlıdır. Bazı kayıt adları dilbilgisel olarak doğal olmayabilir. Dağıtılan ağırlıklar R346 veya B01’den başlamadı. Özel eğitim soruları ve geçmiş modellerin çıktıları veri hazırlama, eğitim veya tur seçimi için kullanılmadı.

## Eğitim ayarları

| Ayar | Değer |
| --- | --- |
| Başlangıç | Özgün model, rastgele başlatılmış karar katmanı |
| Güncellenen gövde | Son katmanda dikkat çıkışı, MLP çıkışı ve iki normalizasyon. 20.975.616 parametre |
| Karar katmanı | 261.677 parametre |
| Eniyileyici | AdamW, ağırlık azaltımı 0,01 |
| En yüksek öğrenme oranı | Gövde 0,000016 ve karar katmanı 0,0007 |
| Plan | İlk %6 ısınma, ardından kosinüs azalışı |
| Tohum | Veri 629331, ağ 629332 |
| Grup büyüklüğü | 32 |
| Toplam | 6 tur, 1.200 adım. M4 Max üzerinde ön hesaplama dâhil yaklaşık 411 sn |
| Kayıp | Tam küme NLL + 0,65 × seçenek durumu + 0,25 × boyut + 0,25 × eksik bilgi |
| Tur seçimi | En yüksek doğrulama tam eşleşmesi, eşitlikte daha düşük NLL |
| Kalibrasyon | Her turda 0,6–3,0 arasında 0,1 adımla en düşük doğrulama NLL |
| Seçilen | 4. tur, 800. güncelleme, sıcaklık 1,0 |

Doğrulama doğruları sırasıyla 309, 315, 323, 327, 307 ve 312 oldu. Tüm dört gövde tensöründeki değişimin normları ve ağın kayıt özeti [training.json](training.json) dosyasındadır. Bunlar belirli donanım ve yazılım sürümlerindeki bir koşunun değerleridir. Farklı hızlandırıcılarda birebir aynı ağırlıklar garanti edilmez.

## Yeniden üretim

[Kurulumu](README.md) tamamlayın. Paket dizininden çalıştırın. Özgün modele izinli erişim ve kaynakları indirmek için internet gerekir. Sadece örnekleri çalıştırmak için yeniden eğitim gerekmez. Çıktılar yeni bir dizine yazılır. Aynı dizini doluyken yeniden kullanmayın.

```bash
python b02_clean.py
python train.py --out run-b02
python train_evidence.py --out run-b02/evidence.json
python bundle.py --directory run-b02
python check_status.py --directory run-b02 --report run-b02/validation.json
python decide.py --example --directory run-b02 --details
```

İlk adım MASSIVE metin arşivini ve sabit Gitea çevirilerini indirir. `train.py` kaynak, kod ve veri özetlerini doğrular. Dosyaları UTF-8 ve LF olarak saklayın. Ham veri, günlükler ve erişim bilgileri dağıtıma dahil edilmez. Tam eğitim Mac’te güç bağlantısı ve en az 6,5 GiB serbest disk alanını denetler. Ağın değişmeyen bölümü bir kez çalıştırılır. Önbellek yaklaşık 3.150 MiB ana bellek kullanır. Çalışma zamanı ve model ayrıca bellek gerektirir.

Dağıtılan ağırlıkları yeniden eğitmeden 800 durum listesinde sınamak için `python b02_clean.py` ardından `python check_status.py --report benim-sonucum.json` çalıştırın. Bu işlemde `--directory` belirtilmezse paket klasörü kullanılır. Kontroller için `python -m unittest discover -p "test_*.py"` yeterlidir. Kod doğrulama için Python önermelerini kullandığından `-O` seçeneğini kullanmayın.
