import sys
sys.path.insert(0, 'src')
sys.path.insert(0, '.')
from src.extract_toc import extract_stair_toc
from src.baseline_retriever import BM25ChunkedRetriever
from src.inference_engine import STAIRInferenceEngine
print('All core imports OK')
engine = STAIRInferenceEngine()
print('Engine loaded with', len(engine.leaves), 'leaves')
print('Hallucination rate:', engine.metrics["hallucination_rate"])
res = engine.predict_leaf("What are Python dict time complexities?")
print('Valid prediction:', res["is_valid"], "leaf:", res["predicted_leaf"])