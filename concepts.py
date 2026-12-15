"""Literal uncertainty and negation for local evidence, never a list of answers.
Built with Bilge — https://bilge.gov.tr/license
"""

# Exact phrases only. These are intentionally narrower than every possible paraphrase.
# Separate speech about an unresolved status from an explicit rejection.
UNCERTAIN = """
unknown|unreported|unverified|uncertain|unconfirmed|unspecified|not yet known|not known|no information|no data|no record|not recorded|not documented|not specified|not provided|not stated|not clear|not yet confirmed|unclear|missing|unavailable|not available|awaiting confirmation|undetermined|not disclosed
bilinmiyor|belirsiz|belirtilmemiş|belirtilmedi|belli değil|net değil|bilgi yok|eksik|veri yok|kayıt yok|doğrulanmadı|açıklanmadı|henüz belli değil|henüz bilinmiyor|teyit edilmedi
inconnu|inconnue|inconnues|indéterminé|indéterminée|non renseigné|non renseignée|non précisé|non précisée|information manquante|en attente de confirmation|aucune donnée|aucune information|pas encore connu|pas encore connue|incertain|incertaine|manquant|manquante
unbekannt|ungeklärt|unbestätigt|unklar|fehlt|fehlen|keine angabe|keine angaben|keine daten|nicht bekannt|nicht angegeben|nicht erfasst|nicht dokumentiert|nicht verfügbar|nicht bestätigt|noch offen
desconocido|desconocida|incierto|incierta|sin datos|no consta|no se sabe|sin información|no se indica|no disponible|se desconoce|sin confirmar|no especificado|no especificada|falta información|por confirmar
desconhecido|desconhecida|não consta|sem dados|não informado|não informada|não disponível|não especificado|não especificada|sem informação|sem registro|não se sabe|por confirmar
sconosciuto|sconosciuta|incerto|incerta|non disponibile|non indicato|non indicata|non specificato|non specificata|non è noto|non è nota|mancante|non si sa|da confermare
onbekend|ontbreekt|ontbreken|onduidelijk|onzeker|niet bekend|niet beschikbaar|niet vermeld|niet opgegeven|geen gegevens
nieznany|nieznana|nieznane|nie wiadomo|brak danych|brak informacji|nie podano|nie określono|nie ustalono|nieznany status|niejasne|niepotwierdzone
неизвестно|неизвестен|неизвестна|нет данных|данных нет|нет сведений|не указан|не указана|не указано|неясно|не сообщается|отсутствуют данные|не подтверждено|не определено|сведений нет
غير معروف|غير معروفة|غير متوفر|غير متوفرة|غير محدد|غير محددة|غير معلوم|غير معلومة|مجهول|مجهولة|لا توجد بيانات|لا توجد معلومات|لم يذكر|لم تُذكر|لم يحدد|لم يُحدد|غير واضح|غير واضحة|غير مؤكد|غير مؤكدة
نامشخص|معلوم نیست|اطلاعی نیست|ثبت نشده|نامعلوم
نامعلوم|معلوم نہیں|درج نہیں|واضح نہیں|معلومات نہیں|غیر واضح|بتایا نہیں گیا|تصدیق نہیں ہوئی
अज्ञात|पता नहीं|ज्ञात नहीं|स्पष्ट नहीं|उपलब्ध नहीं|जानकारी नहीं|जानकारी उपलब्ध नहीं|दर्ज नहीं|उल्लेख नहीं|अनिश्चित|पुष्टि नहीं हुई
অজানা|জানা নেই|জানা যায়নি|জানা যায়নি|তথ্য নেই|অনিশ্চিত|উল্লেখ করা হয়নি|উল্লেখ নেই|নিশ্চিত নয়|স্পষ্ট নয়
tidak diketahui|belum diketahui|tidak jelas|tidak disebutkan|tidak tersedia|tidak tercatat|tidak ada data|tidak ada informasi|belum pasti|belum dikonfirmasi
không rõ|chưa rõ|chưa biết|không biết|không có thông tin|không có dữ liệu|chưa có thông tin|chưa xác nhận|không được ghi nhận|không được nêu|chưa xác định
haijulikani|hajulikani|hakuna taarifa|hakuna data|haijatajwa|haijathibitishwa|haijabainishwa|bado haijulikani
未知|不明|不详|尚不清楚|不清楚|未说明|未公布|无数据|暂无数据|未提供|未记录|无法确定|未确定|未确认|待确认|缺失|没有信息|暂无信息|不確定|未紀錄
不詳|未定|未確認|未記載|記載なし|記録なし|記録がない|記録がありません|情報なし|情報がない|わからない|分からない|不確か|明記されていない
알 수 없|알려지지 않|미확인|미정|불명|기록 없음|정보 없음|정보가 없|기록이 없|미기재|명시되지 않|확인되지 않|불분명|자료 없음
okänd|okänt|saknas|inte angivet|tuntematon|ei tiedossa|puuttuu|άγνωστο|άγνωστη|άγνωστος|ismeretlen|nincs adat|óþekkt|óþekktur
"""
NEGATE = """
no|not|without|never|değil|yok|hayır|kein|keine|nicht|pas|non|sans|aucun|aucune|sin|não|sem|nessun|geen|niet|nie|нет|не|без|لا|لم|ليس|نہیں|नहीं|নয়|না|tidak|bukan|không|siyo|hakuna|否|没有|不通过|不可|なし|ない|아니|않음|nej|inte|ei|όχι|nem|ekki|نیست
"""
