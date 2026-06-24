"""Minimal B-Rep inference entrypoint (TransformersEngine only).

Example:
    BREP_DATA_ROOT=/workspace/datas/breps \
    python examples/train/multimodal/brep/infer.py \
        --model output/qwen3_vl_brep_stage2/checkpoint-last \
        --brep /workspace/datas/breps/00000126.bin \
        --prompt "请描述这个CAD零件的几何特征。"
"""
import argparse

from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Stage-2 full checkpoint or merged model')
    parser.add_argument('--adapter', help='Optional stage-3 LoRA checkpoint')
    parser.add_argument('--brep', required=True, help='Preprocessed DGL .bin file')
    parser.add_argument('--prompt', default='请描述这个CAD零件的几何特征。')
    parser.add_argument('--max-tokens', type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()
    engine = TransformersEngine(
        args.model,
        model_type='qwen3_vl_brep',
        template_type='qwen3_vl_brep',
        adapters=[args.adapter] if args.adapter else None,
        max_batch_size=1,
    )
    request = InferRequest(
        messages=[{'role': 'user', 'content': f'<brep>{args.prompt}'}],
        breps=[args.brep],
    )
    response = engine.infer([request], RequestConfig(max_tokens=args.max_tokens, temperature=0))[0]
    print(response.choices[0].message.content)


if __name__ == '__main__':
    main()
