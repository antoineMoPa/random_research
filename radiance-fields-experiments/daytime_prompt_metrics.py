"""Record canonical/held-out prompt RMSE as informational metrics, without a gate."""
import argparse
from importlib import import_module
from statistics import mean
import torch
from overnight_gate import teacher, PromptPipeline, read, write, DATA, ROOT
from latent_report import bounded_embeddings
from run_streamed_radiance_growth import scores
from radiance_cycle.object_series import ERROR_KEY
import trace_detail

@torch.inference_mode()
def main(number):
    folder=DATA/str(number)
    record=read(folder/'provenance.json')
    model=PromptPipeline(trace_detail.load_model(number),teacher()).eval()
    corpus,text,dataset,prompt_set=trace_detail.pipeline.scenes.data.expanded_corpus()
    assert trace_detail.pipeline.training.digest(dataset)==record['dataset_sha256']
    prompts=read(DATA/prompt_set)
    assert prompts['objects']==[spec['name'] for spec in corpus.specs]
    held=bounded_embeddings(prompts['held_out'],ROOT)
    result={}
    for name,vectors in [('canonical',text)]+[(f'held_out_{i+1}',value) for i,value in enumerate(held)]:
        measured=scores(model,corpus,vectors)
        average=mean(row[ERROR_KEY] for row in measured.values())
        result[name]=dict(mean_rmse=average,objects={key:row[ERROR_KEY] for key,row in measured.items()})
        print(number,name,average,flush=True)
        write(folder/'prompt-rmse.json',dict(prompts=result,teacher_experiment=117,informational=True))
    record['prompt_set']=prompt_set
    write(folder/'provenance.json',record)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('number',type=int)
    main(p.parse_args().number)
