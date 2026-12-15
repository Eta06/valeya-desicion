# Kaynaklar

**[Built with Bilge](https://bilge.gov.tr/license) · Bilge ile geliştirilmiştir**

Bu çalışma, TÜBİTAK BİLGEM tarafından geliştirilen [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/tree/fe3d333f21dca7dc28d62bffc9d9a8660f2efd16) modelinden türetilmiştir. Bağımsız bir araştırma çalışmasıdır. TÜBİTAK veya TÜBİTAK BİLGEM bu çalışmayı desteklememiş, sınamamış veya onaylamamıştır. Modelin adı **Valeya Set Reader**. Özgün model hakkı © 2026 TÜBİTAK BİLGEM. Türetilmiş ağırlıklar bilge-community-1.0 koşulları altındadır. [Lisans](LICENSE), [bildirim](NOTICE) ve [isimlendirme koşulları](TRADEMARK.md) pakette yer alır.

**Yapılan değişiklikler** son katmanın çıkış ve ileri besleme izdüşümlerini ve iki normalizasyonu günceller. Seçenek kümelerini değerlendiren bir sınıflandırıcı ve açık durum ifadelerine duyarlı bir katman eklendi. Özgün model dosyaları değiştirilmez. Ağırlık dosyasında değiştirilen tensörlerin son değerleri ve yeni karar katmanı bulunur.

## Eğitim materyali

- Jack FitzGerald ve diğerleri, [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive), [makale](https://arxiv.org/abs/2204.08582). Yirmi yerelin eğitim bölümündeki 21 türden kısa adlar süzüldü ve yeni durum listelerindeki kayıtları adlandırmak için kullanıldı. Dağıtımda ham kayıtlar yoktur. [MASSIVE lisansı](licenses/massive/LICENSE), [kaynak gösterimi](licenses/massive/CITATION.md) ve [bildirim](licenses/massive/NOTICE.md).
- Emanuele Bastianelli ve diğerleri, [SLURP](https://aclanthology.org/2020.emnlp-main.588/). MASSIVE, SLURP metninin çevirilerini ve bazı özgün metinlerini içerir. [Kaynak lisansı](https://github.com/pswietojanski/slurp/blob/master/LICENSE.txt) ve [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ses kullanılmadı.
- [Gitea çevirileri](https://github.com/go-gitea/gitea/tree/11aadf6fc5096e39523e4e9b50fcf32cbfb7a84f/options/locale) ve [çevirmen listesi](https://github.com/go-gitea/gitea/blob/11aadf6fc5096e39523e4e9b50fcf32cbfb7a84f/options/locale/TRANSLATORS). Durum çiftleri, zaman başlıkları ve olay şablonları seçilerek kayıt ve soru biçimine dönüştürüldü. [MIT lisansı](licenses/gitea/LICENSE).

Araştırma gruplarının veya veri sağlayıcılarının bu örnekleri ya da sonuçları onayladığı anlamı çıkarılmamalıdır. Kodun örnekleri ve çıktı olasılıkları araştırma amaçlıdır.
