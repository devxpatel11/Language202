"""Study configuration: cells, label glosses, budgets and paths. Fixed before the LLM runs."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
SEED = 20261227
TEST_N = 400
BUDGETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
MARGIN = 0.01            # non-inferiority margin on macro-F1

N = lambda *p: list(p)
# original label -> (canonical id, English gloss shown to the LLM)
NEWS = {
 "Bengali": {"technology":"Technology","state":"State news (West Bengal)","politics":"Politics","national":"National news (India)","lifestyle":"Lifestyle","editorial":"Editorial or opinion","sports":"Sports","entertainment":"Entertainment","kolkata":"Kolkata city news","international":"International news"},
 "English": {"Business":"Business","Health":"Health","Education":"Education","Lifestyle":"Lifestyle","Elections":"Elections","Technology":"Technology","India":"National news (India)","Entertainment":"Entertainment","World":"International news","Sports":"Sports","Science":"Science","Auto":"Automobiles"},
 "Gujarati": {"International":"International news","State":"State news (Gujarat)","Nation":"National news (India)","Business":"Business","Entertainment":"Entertainment","Sports":"Sports","Astro":"Astrology and religion","Technology":"Technology","Crime":"Crime","Auto":"Automobiles"},
 "Hindi": {"international":"International news","business":"Business","entertainment":"Entertainment","technology-news":"Technology","khel":"Sports","health-news-hindi":"Health","national":"National news (India)","politics":"Politics","education":"Education","automobile":"Automobiles","crime-news-hindi":"Crime"},
 "Kannada": {"Nation":"National news (India)","Entertainment":"Entertainment","International":"International news","State":"State news (Karnataka)","Business":"Business","Crime":"Crime","Politics":"Politics","Sports":"Sports","Technology":"Technology","Cuisine":"Food and recipes"},
 "Malayalam": {"gulf":"Gulf news (Middle East and expatriates)","sports":"Sports","crime":"Crime","lifestyle":"Lifestyle","opinion":"Editorial or opinion","kerala":"State news (Kerala)","technology":"Technology","entertainment":"Entertainment","national":"National news (India)","international":"International news"},
 "Marathi": {"Manoranjan":"Entertainment","Crime":"Crime","Politics":"Politics","Tech":"Technology","International":"International news","Health":"Health","Fashion":"Fashion and beauty","Sports":"Sports","Auto":"Automobiles","Bhakti":"Religion and devotion","Travel":"Travel","Education":"Education"},
 "Odia": {"lifestyle":"Lifestyle","entertainment":"Entertainment","crime":"Crime","business":"Business","editorial":"Editorial or opinion","sports":"Sports","news":"General news","politics":"Politics","health":"Health","career":"Jobs and careers"},
 "Punjabi": {"World":"International news","Lifestyle":"Lifestyle","Sports":"Sports","Transfer & Appointments":"Official transfers and appointments","Education":"Education","Literature":"Literature","Religious":"Religion","National":"National news (India)","Health":"Health","Crime":"Crime"},
 "Tamil": {"Crime":"Crime","Politics":"Politics","Covid":"COVID-19","Sports":"Sports","Business":"Business","Spirituals":"Religion and spirituality","Cinema":"Cinema and entertainment","India":"National news (India)","World":"International news","Technology":"Technology"},
 "Telugu": {"politics":"Politics","world":"International news","lifestyle":"Lifestyle","sports":"Sports","crime":"Crime","entertainment":"Entertainment","business":"Business","jobs":"Jobs and recruitment","education":"Education","tech":"Technology"},
}
ISO = {"Bengali":"bn","English":"en","Gujarati":"gu","Hindi":"hi","Kannada":"kn","Malayalam":"ml","Marathi":"mr","Odia":"or","Punjabi":"pa","Tamil":"ta","Telugu":"te"}
SUBJ = {
 "mr-hate": ("Marathi","social media post","the type of offensive content",{"HATE":"Hate speech against a person or group","OFFN":"Offensive or insulting, but not hate","PRFN":"Contains profanity or swear words","NOT":"Not offensive"}),
 "mr-sent": ("Marathi","political tweet","its sentiment",{"1":"Positive","0":"Neutral","-1":"Negative"}),
 "mr-review": ("Marathi","movie review sentence","its sentiment",{"1":"Positive","0":"Neutral","-1":"Negative"}),
 "bn-hate": ("Bengali","hateful social media comment","what the hate is directed at",{"Personal":"A person (personal attack)","Geopolitical":"A country or geopolitical group","Religious":"A religion or religious group","Political":"A political party or politician"}),
 "bn-sent": ("Bengali","comment on a drama video","its sentiment",{"positive":"Positive","negative":"Negative"}),
}
CELLS = {f"{ISO[l]}-news": dict(lang=l, noun="news headline", what="its news category", labels=m, task="topic") for l, m in NEWS.items()}
for k, (l, noun, what, m) in SUBJ.items():
    CELLS[k] = dict(lang=l, noun=noun, what=what, labels=m, task="subjective")
# Joshi et al. (2020) resource class, 0-5
JOSHI = {"English":5,"Hindi":4,"Bengali":3,"Tamil":3,"Marathi":2,"Punjabi":2,"Gujarati":1,"Kannada":1,"Malayalam":1,"Odia":1,"Telugu":1}
