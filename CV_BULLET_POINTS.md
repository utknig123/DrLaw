# DrLAW V2 - CV Bullet Points

## 4 Tech-Deep Bullet Points

• **Architected a dual-model critique-refinement pipeline** combining Groq API (llama-3.1-8b) for generation/refinement with a locally fine-tuned distilgpt2 model for 8-category error analysis, achieving **90-95% answer accuracy** (up from 75-80%) with **7-13s latency** per query

• **Implemented LoRA fine-tuning** on distilgpt2 using 1,000 synthetic legal examples, achieving **+44% category coverage improvement** and **+25% error detection rate** while training only **0.36% of model parameters** (295K/82M) in 30 minutes on CPU

• **Built a RAG system** with FAISS vector database and Sentence Transformers (paraphrase-albert-small-v2) for semantic document retrieval, integrating PDF processing, embedding generation, and context-aware answer generation into the critique-refinement pipeline

• **Designed a cost-optimized hybrid architecture** combining cloud LLM APIs with local CPU inference, achieving **$0.0001-0.0003 per query** operational cost while maintaining zero latency penalty through parallel model loading and efficient tokenization

---

## Accuracy Improvement Explanation (2-3 lines for CV)

**Accuracy improved from 75-80% to 90-95%** through LoRA fine-tuning of the critique model (distilgpt2) on 1,000 synthetic legal examples. The fine-tuned model generated more comprehensive critiques covering **6.5/8 error categories** (vs 4.5/8 base), enabling the refinement model to identify and correct more errors, resulting in higher-quality final answers.