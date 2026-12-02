"""German seed words for the emotion (affect) and reason (cognition) poles.

Source: the final English stem lists of Gennaro and Ash (2022), dictionary_affect.pkl (629 stems) and
dictionary_cognition.pkl (169 stems), in their CC BY 4.0 replication package (Zenodo record 5748084).
Those lists are themselves built from the LIWC 2015 'affect' and 'cogproc' categories.
Translation into German: done by Claude (Anthropic) on 1 Dec 2026, word by word, one to three common
German words per English stem, slang and stems with no German equivalent left out. Not a validated
dictionary: the same filtering steps as in the paper are applied afterwards (keep words in the embedding
vocabulary, drop words in both lists, drop the 25% farthest from the list centroid, drop stopwords),
and the result is checked by reading the nearest words of each pole.
"""

AFFECT_DE = """
verlassen aufgeben schmerzen weh anbeten verehren schmücken abenteuer abenteuerlich widrig nachteilig gegner widersacher
zuneigung liebevoll ängstlich furcht aggressiv aggression angreifer aggressor aufgewühlt aufgeregt qual qualvoll todesangst
zustimmen einverstanden alarm alarmierend panikmache erstaunlich erstaunt amüsant amüsiert wut zorn wütend zornig wütender
seelenqual verärgert ärgerlich lästig feindselig angst ängste beängstigend teilnahmslos gleichgültigkeit entsetzlich entsetzt
arrogant arroganz beschämt angriff überfall angreifen attackieren attraktiv anziehend abneigung abscheu ehrfurcht großartig
fantastisch prügeln mistkerl schlachtfeld geschlagen geliebt wohltuend nützlich gutartig trauer hinterbliebene bitter bitterkeit
bittersüß schuld beschuldigen vorwurf schuldlos tadelnswert gesegnet mutig kühn wagemutig langeweile stören belästigen tapfer
tapferste brillanz brillant pleite brutal brutalität belastend lästig ruhig gelassen ruhiger sorglos leichtfertig beiläufig
betrügen betrug jubel heiter fröhlich hegen schätzen kichern niedergeschlagenheit mitgefühl barmherzig mitfühlend klagen beschweren
kompliment verurteilend verächtlich zufrieden widersprechen widersprüchlich mut couragiert mist verrückt wahnsinnig grausam
grausamkeit zerschlagen zermalmen erdrücken fluch verfluchen niedlich zynisch zynismus verdammt verdammnis benommen verfall
verfallen anständig täuschung defätistisch abwehr wehrlos herabwürdigen erniedrigen köstlich deprimiert depression bedrückend
verzweiflung verzweifelt verachten verachtung verwüstet verheerend teufel teuflisch würdevoll würde uneinig enttäuscht enttäuschung
katastrophe katastrophal unbehagen entmutigen schande schändlich ekel ekelhaft angewidert entmutigend unehre bestürzung bestürzt
verrufen unzufriedenheit verstört not elend misstrauen göttlich beherrschen herrschaft untergang verhängnis grauen fürchten dumm
dümmer leer leere ermutigen ermutigung energisch genießen freude freuen wütend rasend begeisterung begeistert neid neidisch
fabelhaft fairer gerechter treulos gefälscht falsch fantasie fantastisch tödlich verhängnisvoll fatalistisch erschöpfung müdigkeit
makellos furchtlos wildheit wild heftig feurig kämpfen kampf schmeicheln schmeichelei flirten zärtlich narr töricht verboten
verbieten gekämpft hektisch panisch ausrasten unheimlich schreck erschrecken erschrocken frustriert frustration kochen spaß lustig
lustiger zorn großzügigkeit großzügig sanft sanfter kichern glanz düster trübsinn düsterkeit ruhm verherrlichen glorreich prächtig
klatsch gnädig dankbar dankbarkeit genugtuung größte gier gierig habgier kummer trauern beklagen beschwerde missstand schwerwiegend
grimmig grimasse grinsen griesgrämig groll schuldgefühl schuld gutaussehend glücklicher glücklichste belästigung schaden schaden
schädlich harmlos hart schroff hassen hass hasser heimsuchen heilen heilung gesund herzlich herzlos herzerwärmend hölle höllisch
hilflos hilflosigkeit held heldenhaft heldin heldentum heimweh ehrlich ehrlichkeit hurra hoffnungslos hoffnungslosigkeit schrecklich
abscheulich horror schrecken feindlich feindseligkeit umarmen umarmung demütigen demütigung humor humorlos idiot ignorant unmoralisch
ungeduldig unhöflich beeindruckend anreiz inkompetent unwirksam hemmen unschuldig unschuld unsicher unsicherheit unaufrichtig
beleidigen beleidigung einschüchtern einschüchterung beleben irrational gereizt reizen isoliert isolation isolationistisch
eifersüchtig eifersucht trottel witz scherz scherzen freudlos freudig mörder töten küssen kuss lahm lachen lachen faul faulheit
lügner lebhaft einsam einsamkeit lausig lieblos lieblich loyalität treue wahnsinnig verrückt prachtvoll großartig wahnsinniger
gemein gemeinste melancholie melancholisch durcheinander chaos geizig elend verspotten spott missbrauchen schmarotzen stimmung
laune trottel trauern trauernde mord ermorden nörgeln garstig fies ordentlich bedürftig nervös neurotisch netter nettigkeit albtraum
taub gefühllos besessen besessenheit beleidigt kränken anstößig offensiv opportunistisch optimismus optimistisch empörend empörung
empört überwältigen überwältigend schmerzlos panik panisch paranoia paranoid leidenschaft leidenschaftlich leidenschaftslos
erbärmlich pervers pessimismus pessimistisch pest versteinert phobie heuchlerisch mitleid bemitleidenswert spielen erfreuen gefallen
vergnügen vergiften gift arm ärmer ärmste beliebt machtlos ohnmächtig loben lob kostbar vorurteil voreingenommen hübscher stolz
stolzer stolzeste aufdringlich rasen raserei ranzig vergewaltigung beruhigen beruhigend stinken jubeln entspannen entspannt
widerwillig unterdrücken unterdrückung übelnehmen groll unruhig ruhelos rache belohnen belohnung reicher lächerlich lächerlichkeit
starr romantisch verdorben faul unverschämt ruinieren zerstören ruin traurig trauriger traurigkeit sarkasmus sarkastisch erschrecken
gruselig beängstigend schreien schrei egoistisch selbstsüchtig erschüttern zittern scham schämen schamlos schüchtern schüchternheit
anwidern kränker übel seufzen albern sünde aufrichtig finster unheilvoll lächeln lächeln ersticken selbstgefällig snob schluchzen
gesellig glänzend pracht schal stottern erschrecken stehlen gestank stinken anspannung belastung stärken stärker stärkste ringen
kämpfen stur hartnäckig betäuben fassungslos dumm dummheit leiden leid süßer schatz tränen weinen necken langweilig spannung
schrecklich furchtbar großartig erschreckend schrecken terror terrorist dieb stehlen drohung bedrohung drohen bedrohen nervenkitzel
furchtsam ängstlich tolerieren folter foltern zäh tragödie tragisch trauma traumatisch beben zittern banal triumphierend trivial
unruhestifter vertrauenswürdig aufruhr hässlich unattraktiv unbequem unkontrolliert unbehaglich unfreundlich undankbar unglücklich
unwichtig unfreundlich ungeliebt unglücklich unangenehm ungeschützt unsicher unerfolgreich unwillkommen beschwingt aufgebracht
eitel eitelkeit bösartig opfer elan bösewicht schurke gewalt gewalttätig tugendhaft tugend lebenswichtig vital erbrechen verletzlich
verwundbar warm wärme schwach schwächen schwächer schwächste schwächling wohlstand reichtum wohlhabend weinerlich seltsam
merkwürdig wohlbefinden weinen jammern hexe hexerei weh wehe sorge sorgen besorgt schlimmer verschlimmern verehren schlimmste
wertlos unrecht missetat
"""

COGNITION_DE = """
abnorm absolut genau genauigkeit anerkennen nachträglich mehrdeutig zweideutig analyse analytisch analysieren ohnehin ungefähr
annähernd willkürlich zuschreiben wette offensichtlich unscharf verwischen grenzwertig kategorisch kausal ursächlich wählen
auswählen klärung klarstellung hinweis anhaltspunkt umfassend verständlich konzentrieren gestehen bewusst bewusstsein folgenreich
bedingt abhängig neugier neugierig entscheidung entscheiden ableiten schlussfolgern schlussfolgerung diagnose diagnostizieren
diagnostisch unterscheiden differenzieren erkennen offenlegen offenlegung entdecken entdeckung unähnlich zweifelhaft fragwürdig
aufklären aufklärung gesamtheit bewerten bewertung alltäglich jedesmal beweiskräftig beweis ausdrücklich explizit erkunden
untersuchen faktor faktisch sachlich machbar durchführbar fundamentalistisch erzeugen hervorbringen echt begreifen erfassen
garantieren garantie vermuten raten hypothese vorstellen vorstellung einbilden implizieren bedeuten implizit unvollständig indirekt
induktion herbeiführen ungleichheit unvermeidlich unfehlbar folgernd einsicht erkenntnis rechtfertigung begründung begründen
erkennbar lernend lektion lehre verknüpfung zusammenhang logik logisch manipulieren sinnvoll bedeutsam sinnlos gemeint auswendig
irreführend rätselhaft geheimnisvoll gehorsam unklar dunkel gelegentlich hervorragend ausstehend wahrnehmen wahrnehmung perspektive
blickwinkel überzeugen überzeugend aussuchen potenzial möglich präzise präzision annahme vermutung vortäuschen wahrscheinlich
probabilistisch nachweis beweisen sprichwörtlich reinheit zweck absicht zufällig rational vernunft vernünftig reagieren reaktion
reaktionär begreifen umordnen erkennbar versöhnen überdenken rekonstruieren verweisen bezug verantwortung verantwortlich antwort
umdenken enthüllen offenbaren sinn verstand lösung irgendwann irgendwie irgendwo aufteilen anregen annehmen vermuten verdacht
verdächtigen theorie theoretisch theoretisieren denker auslösen auslöser eindeutig unbewusst unentschieden unbestreitbar rückgängig
unbekannt fraglos unabhängig ungelöst ungewollt vage variable veränderlich folgerung folglich deshalb daher weil
"""


def words(block):
    out, seen = [], set()
    for w in block.split():
        w = w.strip().lower()
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    return out


AFFECT = words(AFFECT_DE)
COGNITION = words(COGNITION_DE)
