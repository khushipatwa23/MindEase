"""Static text, labels and styles used by the Streamlit app."""

THEME_LABELS = {
    "depression": ("🌧️", "Low mood"),
    "sad": ("💧", "Sadness"),
    "anxiety": ("🌀", "Anxiety & worry"),
    "symptoms": ("🧩", "Intrusive thoughts"),
    "lonely": ("🫂", "Loneliness"),
    "joy": ("🌞", "Joy"),
    "crisis": ("🆘", "Needs support now"),
}

SUGGESTIONS = [
    "😔 I'm feeling low",
    "😰 I can't stop worrying about exams",
    "😴 I can't sleep at night",
    "🌱 I need motivation",
    "🎉 I got some good news today!",
    "💭 I feel lonely",
]

CSS = """
.block-container {padding-top: 1.6rem !important;}
#hero {text-align:center; padding: 0 0 6px;}
#hero h1 {font-size: 2.6rem; margin-bottom: 0; padding-bottom: 0;
  background: linear-gradient(90deg,#7c3aed,#db2777); -webkit-background-clip: text;
  background-clip: text; color: transparent;}
#hero p {opacity: .75; margin-top: 2px;}
.side-card {border-radius: 14px; padding: 14px 16px; margin-bottom: 14px; background: #ffffff;
  border: 1px solid rgba(124,58,237,.18); box-shadow: 0 1px 3px rgba(0,0,0,.04);}
.empty {text-align:center; padding-top: 150px; opacity: .85;}
[data-testid="stSidebar"] button p {text-align:left; width:100%;}
#breathe-wrap {display:flex; flex-direction:column; align-items:center; padding: 40px 0 10px;}
#breathe-circle {width: 230px; height: 230px; border-radius: 50%;
  background: radial-gradient(circle at 35% 35%, #c4b5fd, #7c3aed);
  box-shadow: 0 0 60px rgba(124,58,237,.45); animation: breathe 16s ease-in-out infinite;
  display:flex; align-items:center; justify-content:center; color:#fff; font-size:1.3rem; font-weight:600;}
#breathe-label::after {content: "Breathe in"; animation: label 16s steps(1) infinite;}
@keyframes breathe {0%{transform:scale(.6)} 25%{transform:scale(1)} 50%{transform:scale(1)} 75%{transform:scale(.6)} 100%{transform:scale(.6)}}
@keyframes label {0%{content:"Breathe in"} 25%{content:"Hold"} 50%{content:"Breathe out"} 75%{content:"Hold"}}
"""

BREATHE_HTML = """
<div id="breathe-wrap">
  <div id="breathe-circle"><span id="breathe-label"></span></div>
  <p style="margin-top:32px;max-width:520px;text-align:center;opacity:.8">
    <b>Box breathing</b>: breathe in for 4 seconds, hold for 4, breathe out for 4, hold for 4.
    Follow the circle for a few rounds. It can help calm a racing mind.
  </p>
</div>
"""

HELP_MD = """
### You don't have to go through it alone

**Tele-MANAS (Govt. of India):** free, confidential, 24×7, many languages
📞 **14416** or **1-800-891-4416**

**Emergency:** 📞 **112**

Outside India, contact your local emergency number or a crisis line near you.

---

### About MindEase
MindEase is a student project that offers supportive conversation, self-care ideas and
calming exercises. It is **not** a substitute for a qualified mental-health professional,
diagnosis, treatment, or emergency help.
"""
