"""Generate matched base/SFT caches. GPU inference requires actual Gemma 4 configuration."""
import argparse, hashlib, json
from pathlib import Path
from facts import sanitize

class Summarizer:
    def __init__(self, model_id, system_prompt, user_template, adapter=None, model_class='AutoModelForCausalLM', quantize=False, chat_format='text', max_input=16384, max_new=512):
        import torch, transformers
        self.torch=torch; self.system=system_prompt; self.template=user_template; self.chat_format=chat_format; self.max_input=max_input; self.max_new=max_new
        self.tokenizer=transformers.AutoTokenizer.from_pretrained(model_id)
        kwargs={'device_map':'auto','torch_dtype':'auto'}
        if quantize:
            if not torch.cuda.is_available(): raise RuntimeError('4-bit mode requires compatible CUDA setup')
            kwargs['quantization_config']=transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
        self.model=getattr(transformers,model_class).from_pretrained(model_id,**kwargs)
        if adapter:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,adapter,is_trainable=False)
        self.model.eval()
    def generate(self,raw,sheet):
        r,f=sanitize(raw,sheet)
        user=self.template.replace('{{RAW_JSON}}',json.dumps(r,ensure_ascii=False)).replace('{{FACT_JSON}}',json.dumps(f,ensure_ascii=False))
        def content(s): return [{'type':'text','text':s}] if self.chat_format=='blocks' else s
        messages=[{'role':'system','content':content(self.system)},{'role':'user','content':content(user)}]
        prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
        n=inputs['input_ids'].shape[1]
        if n>self.max_input: raise ValueError(f'Input exceeds limit ({n}); no silent truncation')
        inputs={k:v.to(self.model.device) for k,v in inputs.items()}
        with self.torch.inference_mode():
            out=self.model.generate(**inputs,do_sample=False,max_new_tokens=self.max_new,pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
        result=self.tokenizer.decode(out[0,n:],skip_special_tokens=True).strip()
        if not result: raise ValueError('Empty summary')
        return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--model',required=True); p.add_argument('--mode',choices=['base','sft'],required=True); p.add_argument('--adapter'); p.add_argument('--system-prompt',type=Path,required=True); p.add_argument('--user-template',type=Path,required=True); p.add_argument('--model-class',default='AutoModelForCausalLM'); p.add_argument('--chat-format',choices=['text','blocks'],default='text'); p.add_argument('--quantize',action='store_true'); p.add_argument('--max-input',type=int,default=16384); p.add_argument('--max-new',type=int,default=512); p.add_argument('--test',action='store_true'); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if (a.mode=='sft') != bool(a.adapter): p.error('SFT requires --adapter; base forbids it')
    system=a.system_prompt.read_text(); template=a.user_template.read_text()
    if not all(x in template for x in ('{{RAW_JSON}}','{{FACT_JSON}}')): p.error('User template needs both JSON placeholders')
    manifest=[json.loads(l) for l in (a.root/'globem_prepared/all_manifest.jsonl').read_text().splitlines() if l.strip()]
    split=lambda m: 'val' if m['split']=='validation' else m['split']
    rows=[m for m in manifest if split(m) in (('test',) if a.test else ('train','val'))]
    if not rows: raise ValueError('No samples')
    protocol=hashlib.sha256(json.dumps([a.model,a.mode,a.adapter,system,template,a.model_class,a.chat_format,a.quantize,a.max_input,a.max_new],ensure_ascii=False).encode()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True); done=set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r=json.loads(line)
            if r.get('protocol')!=protocol or r['sample_id'] in done: raise ValueError('Incompatible or duplicate cache; use a new output file')
            done.add(r['sample_id'])
    if set(m['sample_id'] for m in rows)==done: print('Cache already complete'); return
    if not done.issubset({m['sample_id'] for m in rows}): raise ValueError('Cache contains unrelated samples')
    model=Summarizer(a.model,system,template,a.adapter,a.model_class,a.quantize,a.chat_format,a.max_input,a.max_new)
    with a.out.open('a') as fh:
        for i,m in enumerate(rows):
            sid=m['sample_id']
            if sid in done: continue
            raw=json.loads((a.root/m['raw_json']).read_text()); sheet=json.loads((a.root/m['factsheet_json']).read_text())
            if raw['sample_id']!=sid or sheet['sample_id']!=sid: raise ValueError('Manifest mismatch')
            summary=model.generate(raw,sheet)
            fh.write(json.dumps(dict(sample_id=sid,split=split(m),status='success',mode=a.mode,protocol=protocol,summary=summary),ensure_ascii=False)+'\n'); fh.flush(); print(f'{i+1}/{len(rows)}',flush=True)
if __name__=='__main__': main()
