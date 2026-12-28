# Fonts

The fonts Khatkhan was trained and tested with, written by `python -m generator.fonts_table`. `python -m generator.fetch`
gets the open ones and reads each licence at the source. The `not open` ones (the IR standard fonts, the old B-fonts,
FarsiWeb's, and macOS's Arabic-script fonts) are not open, or not clearly so: they were used for training and testing
only (decided 2026-11-27), are never committed or published, and `generator.fetch` does not get them. A font of your
own goes into `KHATKHAN_DATA/fonts/train`. `train` fonts are the only ones
training lines are drawn in; `test` fonts are held out (official-letter look-alikes no training line sees)
and are used to test only. `foreign` fonts draw only words in other scripts beside Persian, labelled as
unreadable (�), so the reader learns to flag them. No font file is in this repository.

Train: 169 files used; test: 7 files used; foreign: 12.

| split | family | file | style | Persian zero | used | licence | source |
|---|---|---|---|---|---|---|---|
| train | albayan | AlBayan-Bold.ttf | sans/kufi | dot | no (letters or weight < 300) | not open | macOS system font AlBayan.ttc |
| train | albayan | AlBayan.ttf | sans/kufi | dot | yes | not open | macOS system font AlBayan.ttc |
| train | alexandria | Alexandria[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/alexandria |
| train | almarai | Almarai-Bold.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/almarai |
| train | almarai | Almarai-ExtraBold.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/almarai |
| train | almarai | Almarai-Light.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/almarai |
| train | almarai | Almarai-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/almarai |
| train | amiri | Amiri-Bold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/amiri |
| train | amiri | Amiri-BoldItalic.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/amiri |
| train | amiri | Amiri-Italic.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/amiri |
| train | amiri | Amiri-Regular.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/amiri |
| train | arefruqaa | ArefRuqaa-Bold.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/arefruqaa |
| train | arefruqaa | ArefRuqaa-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/arefruqaa |
| train | arial | Arial-Bold.ttf | sans/kufi | dot | yes | not open | macOS system font Arial Bold.ttf |
| train | arial | Arial.ttf | sans/kufi | dot | yes | not open | macOS system font Arial.ttf |
| train | arialunicode | ArialUnicode.ttf | sans/kufi | dot | yes | not open | macOS system font Arial Unicode.ttf |
| train | blotus | BLotus.ttf | sans/kufi | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | bmorvarid | BMorvarid.ttf | display | ring | yes | not open | github.com/rahatool/persian-fonts |
| train | bnazanin | BNazanin.ttf | sans/kufi | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | btitr | BTitr-Bold.ttf | sans/kufi | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | btraffic | BTraffic.ttf | sans/kufi | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | byekan | BYekan.ttf | sans/kufi | ring | yes | not open | github.com/rahatool/persian-fonts |
| train | bzar | BZar.ttf | sans/kufi | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | baghdad | Baghdad.ttf | display | dot | yes | not open | macOS system font Baghdad.ttc |
| train | baloobhaijaan2 | BalooBhaijaan2[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/baloobhaijaan2 |
| train | cairo | Cairo[slnt,wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/cairo |
| train | changa | Changa[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/changa |
| train | couriernew | CourierNew-Bold.ttf | display | dot | yes | not open | macOS system font Courier New Bold.ttf |
| train | couriernew | CourierNew.ttf | display | dot | yes | not open | macOS system font Courier New.ttf |
| train | damascus | Damascus-Bold.ttf | sans/kufi | dot | no (letters or weight < 300) | not open | macOS system font Damascus.ttc |
| train | damascus | Damascus.ttf | sans/kufi | dot | yes | not open | macOS system font Damascus.ttc |
| train | decotypenaskh | DecoTypeNaskh.ttf | display | dot | yes | not open | macOS system font DecoTypeNaskh.ttc |
| train | elmessiri | ElMessiri[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/elmessiri |
| train | Estedad | Estedad-Bold.ttf | sans/kufi | ring | yes | OFL-1.1 | github.com/aminabedi68/Estedad |
| train | Estedad | Estedad-Regular.ttf | sans/kufi | ring | yes | OFL-1.1 | github.com/aminabedi68/Estedad |
| train | farsiwebelham | FarsiWebElham.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebhoma | FarsiWebHoma.ttf | sans/kufi | ring | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebkoodak | FarsiWebKoodak.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebnazli | FarsiWebNazli-Bold.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebnazli | FarsiWebNazli.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebroya | FarsiWebRoya-Bold.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebroya | FarsiWebRoya.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebterafik | FarsiWebTerafik-Bold.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebterafik | FarsiWebTerafik.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | farsiwebtitr | FarsiWebTitr-Bold.ttf | sans/kufi | dot | yes | not open | github.com/behnam/fonts-farsiweb |
| train | Gandom | Gandom.ttf | naskh | ring | yes | SIL OFL 1.1; Latin glyphs from Noto Serif, Apache-2.0 | github.com/rastikerdar/gandom-font |
| train | geezapro | GeezaPro-Bold.ttf | sans/kufi | dot | yes | not open | macOS system font GeezaPro.ttc |
| train | geezapro | GeezaPro.ttf | sans/kufi | dot | yes | not open | macOS system font GeezaPro.ttc |
| train | gulzar | Gulzar-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/gulzar |
| train | handjet | Handjet[ELGR,ELSH,wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/handjet |
| train | harmattan | Harmattan-Bold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/harmattan |
| train | harmattan | Harmattan-Medium.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/harmattan |
| train | harmattan | Harmattan-Regular.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/harmattan |
| train | harmattan | Harmattan-SemiBold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/harmattan |
| train | ibmplexsansarabic | IBMPlexSansArabic-Bold.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-ExtraLight.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-Light.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-Medium.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-SemiBold.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | ibmplexsansarabic | IBMPlexSansArabic-Thin.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/ibmplexsansarabic |
| train | iraban | IRAban.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iramir | IRAmir.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irarshia | IRArshia.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irbadr | IRBadr-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irbadr | IRBadr-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irbadr | IRBadr.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | ircompset | IRCompset-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | ircompset | IRCompset-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | ircompset | IRCompset.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irdastnevis | IRDastNevis.ttf | display | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irdavat | IRDavat.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irelham | IRElham.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irentezar | IREntezar.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irfarnaz | IRFarnaz.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irferdosi | IRFerdosi.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irhoma | IRHoma.ttf | sans/kufi | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irjadid | IRJadid.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irkamran | IRKamran.ttf | display | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irkhorasan | IRKhorasan.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irkoodak | IRKoodak.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irlotus | IRLotus-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irlotus | IRLotus-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irlotus | IRLotus.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmaryam | IRMaryam.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmashhad | IRMashhad.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmehr | IRMehr.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmitra | IRMitra-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmitra | IRMitra-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmitra | IRMitra.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irmomtaz | IRMomtaz.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnarges | IRNarges.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnaskh | IRNaskh.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnazanin | IRNazanin-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnazanin | IRNazanin-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnazanin | IRNazanin.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnazli | IRNazli-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irnazli | IRNazli.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irpooya | IRPooya.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irroya | IRRoya-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irroya | IRRoya-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irroya | IRRoya.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irshiraz | IRShiraz.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irsina | IRSina.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irtabassom | IRTabassom.ttf | display | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irtehran | IRTehran.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irterafik | IRTerafik-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irterafik | IRTerafik-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irterafik | IRTerafik.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irtitr | IRTitr.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iryakout | IRYakout-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iryakout | IRYakout-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iryakout | IRYakout.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iryekan | IRYekan-Bold.ttf | sans/kufi | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | iryekan | IRYekan.ttf | sans/kufi | ring | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irzar | IRZar-Bold.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irzar | IRZar-Italic.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irzar | IRZar.ttf | sans/kufi | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irzeytoon | IRZeytoon.ttf | display | dot | yes | not open | github.com/farsi-fonts/IRFonts |
| train | irannastaliq | IranNastaliq.ttf | display | dot | yes | not open | github.com/rahatool/persian-fonts |
| train | jomhuria | Jomhuria-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/jomhuria |
| train | katibeh | Katibeh-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/katibeh |
| train | kufam | Kufam-Italic[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/kufam |
| train | kufam | Kufam[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/kufam |
| train | kufistandardgk | KufiStandardGK.ttf | display | dot | yes | not open | macOS system font KufiStandardGK.ttc |
| train | lalezar | Lalezar-Regular.ttf | display | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/lalezar |
| train | lateef | Lateef-Bold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-ExtraBold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-ExtraLight.ttf | naskh | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-Light.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-Medium.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-Regular.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lateef | Lateef-SemiBold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lateef |
| train | lemonada | Lemonada[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/lemonada |
| train | mada | Mada[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/mada |
| train | marhey | Marhey[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/marhey |
| train | markazitext | MarkaziText[wght].ttf | naskh | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/markazitext |
| train | microsoftsansserif | MicrosoftSansSerif.ttf | sans/kufi | dot | yes | not open | macOS system font Microsoft Sans Serif.ttf |
| train | mirza | Mirza-Bold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/mirza |
| train | mirza | Mirza-Medium.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/mirza |
| train | mirza | Mirza-Regular.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/mirza |
| train | mirza | Mirza-SemiBold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/mirza |
| train | nadeem | Nadeem.ttf | display | dot | yes | not open | macOS system font Nadeem.ttc |
| train | Nahid | Nahid.ttf | naskh | ring | yes | public domain (designer's changes); Roboto glyphs Apache-2.0; DejaVu: Bitstream Vera licence | github.com/rastikerdar/nahid-font |
| train | notokufiarabic | NotoKufiArabic[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notokufiarabic |
| train | notonastaliqurdu | NotoNastaliqUrdu[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notonastaliqurdu |
| train | notosansarabicui | NotoSansArabicUI[wdth,wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansarabicui |
| train | notosansarabic | NotoSansArabic[wdth,wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansarabic |
| train | Parastoo | Parastoo-Bold.ttf | naskh | ring | yes | OFL-1.1 | github.com/rastikerdar/parastoo-font |
| train | Parastoo | Parastoo.ttf | naskh | ring | yes | OFL-1.1 | github.com/rastikerdar/parastoo-font |
| train | playpensansarabic | PlaypenSansArabic[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/playpensansarabic |
| train | rakkas | Rakkas-Regular.ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/rakkas |
| train | readexpro | ReadexPro[HEXP,wght].ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/readexpro |
| train | reemkufi | ReemKufi[wght].ttf | display | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/reemkufi |
| train | rubik | Rubik-Italic[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/rubik |
| train | rubik | Rubik[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/rubik |
| train | Sahel | Sahel-Bold.ttf | sans/kufi | ring | yes | SIL OFL 1.1 | github.com/rastikerdar/sahel-font |
| train | Sahel | Sahel.ttf | sans/kufi | ring | yes | SIL OFL 1.1 | github.com/rastikerdar/sahel-font |
| train | Samim | Samim-Bold.ttf | sans/kufi | ring | yes | SIL OFL 1.1; Latin glyphs from Open Sans, Apache-2.0 | github.com/rastikerdar/samim-font |
| train | Samim | Samim.ttf | sans/kufi | ring | yes | SIL OFL 1.1; Latin glyphs from Open Sans, Apache-2.0 | github.com/rastikerdar/samim-font |
| train | scheherazadenew | ScheherazadeNew-Bold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/scheherazadenew |
| train | scheherazadenew | ScheherazadeNew-Medium.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/scheherazadenew |
| train | scheherazadenew | ScheherazadeNew-Regular.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/scheherazadenew |
| train | scheherazadenew | ScheherazadeNew-SemiBold.ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/scheherazadenew |
| train | Shabnam | Shabnam-Bold.ttf | sans/kufi | ring | yes | SIL OFL 1.1; Latin glyphs from Roboto, Apache-2.0 | github.com/rastikerdar/shabnam-font |
| train | Shabnam | Shabnam.ttf | sans/kufi | ring | yes | SIL OFL 1.1; Latin glyphs from Roboto, Apache-2.0 | github.com/rastikerdar/shabnam-font |
| train | tahoma | Tahoma-Bold.ttf | sans/kufi | dot | yes | not open | macOS system font Tahoma Bold.ttf |
| train | tahoma | Tahoma.ttf | sans/kufi | dot | yes | not open | macOS system font Tahoma.ttf |
| train | tajawal | Tajawal-Black.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-Bold.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-ExtraBold.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-ExtraLight.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-Light.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-Medium.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | tajawal | Tajawal-Regular.ttf | sans/kufi | dot | no (letters or weight < 300) | OFL | github.com/google/fonts/tree/main/ofl/tajawal |
| train | Tanha | Tanha.ttf | sans/kufi | ring | yes | public domain (designer's changes); Roboto glyphs Apache-2.0; DejaVu: Bitstream Vera licence | github.com/rastikerdar/tanha-font |
| train | timesnewroman | TimesNewRoman-Bold.ttf | sans/kufi | dot | yes | not open | macOS system font Times New Roman Bold.ttf |
| train | timesnewroman | TimesNewRoman.ttf | sans/kufi | dot | yes | not open | macOS system font Times New Roman.ttf |
| train | yekan | Yekan.ttf | sans/kufi | ring | yes | not open | github.com/DediData/Yekan-Font |
| train | Zain | Zain-Bold.ttf | sans/kufi | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/zain |
| train | Zain | Zain-Light.ttf | sans/kufi | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/zain |
| train | Zain | Zain-Regular.ttf | sans/kufi | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/zain |
| test | Behdad | Behdad-Regular.ttf | naskh | ring | yes | OFL-1.1 | github.com/font-store/BehdadFont |
| test | Beiruti | Beiruti[wght].ttf | sans/kufi | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/beiruti |
| test | Mikhak | Mikhak-Bold.ttf | sans/kufi | ring | yes | OFL-1.1 | github.com/aminabedi68/Mikhak |
| test | Mikhak | Mikhak-Regular.ttf | sans/kufi | ring | yes | OFL-1.1 | github.com/aminabedi68/Mikhak |
| test | Noto Naskh Arabic UI | NotoNaskhArabicUI[wght].ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notonaskharabicui |
| test | Noto Naskh Arabic | NotoNaskhArabic[wght].ttf | naskh | dot | yes | OFL | github.com/google/fonts/tree/main/ofl/notonaskharabic |
| test | Vazirmatn | Vazirmatn[wght].ttf | sans/kufi | ring | yes | OFL | github.com/google/fonts/tree/main/ofl/vazirmatn |
| foreign | notosansarmenian | NotoSansArmenian[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansarmenian |
| foreign | notosansdevanagari | NotoSansDevanagari[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansdevanagari |
| foreign | notosansgeorgian | NotoSansGeorgian[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansgeorgian |
| foreign | notosanshebrew | NotoSansHebrew[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosanshebrew |
| foreign | notosansjp | NotoSansJP[wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansjp |
| foreign | notosanskr | NotoSansKR[wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosanskr |
| foreign | notosanssc | NotoSansSC[wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosanssc |
| foreign | notosansthai | NotoSansThai[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosansthai |
| foreign | notosans | NotoSans[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notosans |
| foreign | notoserif | NotoSerif[wdth,wght].ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/notoserif |
| foreign | ptserif | PT_Serif-Web-Bold.ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/ptserif |
| foreign | ptserif | PT_Serif-Web-Regular.ttf | other script | - | yes | OFL | github.com/google/fonts/tree/main/ofl/ptserif |
