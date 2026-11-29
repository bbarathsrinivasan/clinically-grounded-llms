"""Synthetic-only application; no real health data or unvalidated risk scores."""
import json, os
from pathlib import Path
import streamlit as st
from facts import demo_sheet,template
from pipeline import compose, reasoning_assessment
from feedback import save_demo
st.set_page_config(page_title='Clinically Grounded LLMs',layout='wide')
st.title('Clinically Grounded LLMs'); st.caption('Synthetic demonstration • behavioral monitoring and screening support, not diagnosis')
raw=json.loads((Path(__file__).parent/'examples/synthetic.json').read_text()); sheet=demo_sheet(raw)
summary=template(sheet)
result=compose(sheet,summary)
st.subheader('28-day behavioral history'); st.line_chart({'Sleep duration (min)':raw['daily']['sleep_duration_min'],'Nighttime screen use (min)':raw['daily']['screen_night_min']})
st.subheader('Behavioral summary'); st.write(result['summary']); st.caption('Deterministic template fallback. Live Gemma 4 is not connected.')
with st.expander('Supporting facts',expanded=True):
    for f in result['evidence']: st.write(f"{f['id']}: {f['statement']}")
st.subheader('Evidence-linked wellness guidance')
for g in result['guidance']: st.write(g['guidance']); st.caption('Evidence: '+g['evidence'])
st.info(result['notice']); st.caption(result['screening_status'])
# Optional explicitly configured reasoning model, only on the built-in fictional case.
if os.getenv('REASONER_MODEL'):
    st.subheader('LLM evidence selection (experimental)')
    @st.cache_resource
    def load_reasoner():
        from reasoning import HFReasoner
        return HFReasoner(os.environ['REASONER_MODEL'], model_class=os.getenv('REASONER_MODEL_CLASS','AutoModelForCausalLM'), chat_format=os.getenv('REASONER_CHAT_FORMAT','text'), quantize=os.getenv('REASONER_QUANTIZE')=='1', disable_thinking=os.environ['REASONER_MODEL'].startswith('Qwen/Qwen3-'))
    if st.button('Run reasoning LLM on fictional example'):
        try:
            assessment=reasoning_assessment(sheet,summary,load_reasoner())
            if not assessment['valid']: st.warning('The reasoning output failed validation. No AI-selected guidance shown.')
            else:
                for f in assessment['explanation']: st.write(f['statement'])
                for g in assessment['guidance']: st.write(g['guidance']); st.caption('Evidence: '+g['evidence'])
                for f in assessment['limitations']: st.caption('Limitation: '+f['statement'])
                st.caption('Experimental risk output is deliberately withheld; sensor-only predictions are not clinically validated.')
        except Exception: st.error('Reasoner could not run. Check the configured model and GPU environment.')
st.subheader('Synthetic feedback')
with st.form('feedback'):
    rating=st.selectbox('Summary rating',['accurate','partly','inaccurate']); correction=st.selectbox('Correction',['none','missing_evidence','incorrect_direction','unsupported_claim']); consent=st.checkbox('Save this simulated event locally'); submit=st.form_submit_button('Save demo feedback')
    if submit:
        if not consent: st.warning('No event saved without opt-in.')
        else: save_demo('demo_feedback.sqlite',synthetic=True,consent=True,rating=rating,correction_code=correction); st.success('Synthetic event saved.')
