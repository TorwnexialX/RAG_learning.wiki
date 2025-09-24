# I. RAG简介

## I.1 RAG是什么

**RAG (Retrieval-Augmented Generation)**: 是一种将外部知识库与大语言模型结合的生成方式。在生成回答前，RAG会从**外部数据库**中检索相关信息，再将这些内容与用户问题**一同输入给模型**，以提升回答的准确性与丰富度。

## I.2 RAG解决的问题

RAG 主要用于解决大语言模型知识封闭和记忆有限的问题。传统的 LLM 在训练后知识固定，无法访问最新或外部信息，导致生成内容可能不准确或过时。而 RAG 通过引入外部知识库进行实时检索，解决了以下核心问题：
1. **无法访问实时或特定知识**：例如用户上传的新文档、最新网页资讯，LLM 默认并不了解，RAG 可动态引入。
2. **幻觉问题严重**：模型在不了解时也可能胡编，RAG 提供可控的检索结果以减少幻觉。
3. **上下文窗口限制**：即使知识量巨大，LLM 在一次调用中可接收的上下文有限，RAG 通过索引和检索方式灵活选择相关内容输入模型，提升效果。

# II. RAG工作流程
RAG的工作流本质上是向 LLM 提问一个问题时，RAG 从**数据库中检索相关信息**，并将检索到的信息和问题**注入到 LLM 提示**中，LLM 最后给出答案。以图1为例，对于用户提出的问题 (User Query)，RAG先将其向量化得到Query Vector，接着在向量数据库 (Vector Database) 中寻找相关的数据 (Relevant Data)，接着构建一个含有用户原始问题与相关数据的prompt送入LLM，得到生成回答。
<img width="2180" height="1124" alt="图1: RAG简要工作流" src="https://github.com/user-attachments/assets/71010df5-0ba2-4abf-8f75-15ebfe3e877b" />
要完成以上工作，需要进行以下几步工作：(1)文档向量化与存储；(2)查询检索；(3)文本生成；(4)测评

## II.1 文档向量化与存储 (Embedding and Store)
因为Embedding model的上下文有篇幅限制，所以文档在向量化之前需要对其**先进行分块(chunking)**，使得文档被分为多个相对短的块后**再进行向量化**，这也能更好的提升搜索的精度与准确性。分块的方法也有多种，比如按字数分块，按句按段分块等，来把文档分割至合适大小。具体流程如图2所示，分块后处理得到的数据向量被**统一存储在向量数据库**中（以{vector: source data}格式存储），供之后检索阶段使用。
<img width="3973" height="1998" alt="图2: 文档向量化与存储 流程" src="https://github.com/user-attachments/assets/25ae22cb-41b9-4c1c-a550-cc0baedb5314" />



II.2 查询检索 (Indexing and Retrieval)
对于用户的**提问**，RAG先将其**向量化**，并在向量数据库中**检索top-k**向量来得到相关信息，作为LLM回答的参考。比如在图1中，用户的提问"What is DataFlow from OpenDCAI Lab?"先被embedding model向量化得到query vector，接着再在向量数据库中检索到接近query vector的top-k向量，然后将其对应的信息去除作为回答的参考。

II.3 文本生成 (Generation)
检索到相关信息之后，RAG将用户的原始**请求** {query} 与从数据库中获得的**相关信息** {context}** 一并写入prompt**中(比如以下示例prompt)，使得LLM能够根据相关信息对用户的请求作出更准确、丰富的回答。
```
Context information is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {query}
Answer:
```

II.4 测评 (Evaluation)
这一步需要通过具体的benchmark和metric来测试RAG质量，因而不过多赘述。

III. LlamaIndex上手
LlamaIndex([doc](https://docs.llamaindex.ai/en/stable/)/[github](https://github.com/run-llama/llama_index))是一个用于Context-Augmented LLM的应用框架，其中一个经典且主流的应用即是实现RAG。下面介绍LlamaIndex上手并实现简单RAG demo的过程。
III.1 LlamaIndex实现RAG
> 注意该部分仅结合代码描述思路，不包含全部代码，附录中会提供[LlamaIndex Demo Code](https://wcny4qa9krto.feishu.cn/wiki/HdQWw7CjciXWENkpIHucdXQWn1W#share-SzYDdb1C5o0630x9IE5c0e3onth) (仅回答给定问题)以及[LlamaIndex Evaluation Code](https://wcny4qa9krto.feishu.cn/wiki/HdQWw7CjciXWENkpIHucdXQWn1W#share-MditdBYFHocup0xgp8ictPUfn3f) (在指定benchmark上进行测试)。

1. 环境配置，安装llama_index基础模块及用于本地部署的辅助模块
```bash
pip install llama_index
pip install llama_index-embeddings-huggingface # 用于加载本地embedding model
pip install llama_index-llms-huggingface # 用于加载本地llm
```

2. 加载模型，包括Embedding Model和LLM
```python
Settings.embed_model = HuggingFaceEmbedding(model_name="embedding/model/to/use")
Settings.llm = HuggingFaceLLM(model_name="llm/to/use")
```

3. 从读取数据构建向量索引并存储
```python
# 将外部数据读取为Document对象之和
documents = SimpleDirectoryReader("data").load_data()

# 向量化与存储
index = VectorStoreIndex.from_documents(documents)
index.storage_context.persist(persist_dir="index_dir_name")
```

4. 构建RetrieverQueryEngine用于向量检索
```python
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)
response_synthesizer = get_response_synthesizer()
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.7)],
)
```

5. 对于问题通过RAG辅助回答
```python
query = "Who is Jack Ma?"
response = query_engine.query(query) # 得到在外部数据辅助后得到的回答
```

到这里其实已经完成了RAG辅助生成结果的流程，不过由于该步整合操作多，拆开会更好理解，以下代码包括了 用户**提问** -> **检索**相关信息 -> 用相关信息**构建prompt** -> LLM最终生成 的完整步骤
```python
query = "Who is Jack Ma?" # 用户提问
nodes = retriever.retrieve(query) # 用retriever找到相关信息chunk对应的node

# 引入RAG prompt模板，构建同时含有用户提问与相关信息的prompt
from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT
context_str = "\n\n".join([n.get_content() for n in nodes])
final_prompt = DEFAULT_TEXT_QA_PROMPT.format(context_str=context_str, query_str=query)

# LLM最终生成回答
response = Settings.llm.complete(final_prompt)
```

## III.2 向量化存储文件解析
LlamaIndex在指定文件夹中保存向量索引和元数据时生成的核心存储文件，默认是 JSON 格式，方便持久化和重新加载。特别的，文档被chunking后向量化，每个chunk对应一个下述表格中的node。

| 文件名                     | 作用                                                                                                            |
|----------------------------|-----------------------------------------------------------------------------------------------------------------|
| default__vector_store.json | 存储文本向量（embedding）及其与文档节点的映射关系，是最关键的检索数据来源。                                      |
| docstore.json              | 存储完整的文档节点内容（Node 对象），包括 chunk 文本、元数据、ID 等，用于从向量检索结果还原文本。               |
| graph_store.json           | 存储文档节点之间的结构化关系（如父子节点、层级关系），一般在使用 TreeIndex 或图结构索引时才会有实际内容。       |
| image__vector_store.json   | 如果使用了图像向量检索，会存储图像 embedding 及其与图像 ID 的映射。                                             |
| index_store.json           | 存储整个索引的结构元信息（Index ID、类型、版本等），方便重新加载索引时快速恢复配置。                            |

# IV. FlashRAG上手
FlashRAG [[github](https://github.com/RUC-NLPIR/FlashRAG/)] 是一个用于复现和开发检索增强生成（RAG）研究的Python工具包。其中包括36个预处理的基准RAG数据集和17种RAG算法。下面介绍使用FlashRAG进行index构建与RAG生成的工程实现。
IV.1 FlashRAG构建索引
1. 将语料库整理成以下格式的jsonl文件
```json
{"id": "0", "contents": "..."}
{"id": "1", "contents": "..."}
```
2. bash中使用下列命令调用index_builder建立语料库的对应索引
```bash
python -m flashrag.retriever.index_builder \
    --retrieval_method bge \
    --model_path BAAI/bge-base-en-v1.5 \ # 设置embedding model
    --corpus_path /data0/yqh/FlashRAG/dataset/pool_list_wit.jsonl \ # jsonl文件地址
    --save_dir dataset/ \ # index文件存储地址
    --use_fp16 \
    --max_length 512 \
    --batch_size 256 \
    --pooling_method mean \
    --faiss_type Flat 
```
## IV.2 FlashRAG实现RAG
注意该部分仅结合代码描述思路，不包含全部代码，附录中会提供[FlashRAG Demo Code](https://wcny4qa9krto.feishu.cn/wiki/HdQWw7CjciXWENkpIHucdXQWn1W#share-AEeTdRHFiotMwuxlpnmcMz5dnTg)(仅回答给定问题)以及[FlashRAG Evaluation Code](https://wcny4qa9krto.feishu.cn/wiki/HdQWw7CjciXWENkpIHucdXQWn1W#share-R1RWdBi6zoGa8WxiCqfcqT0En4b)(在指定benchmark上进行测试)。

1. 配置环境，注意采用python>=3.10的版本
```bash
git clone https://github.com/RUC-NLPIR/FlashRAG.git
cd FlashRAG
pip install -e .
```
特别的，pip安装不了faiss包，需要通过conda 安装
```bash
# 仅CPU版本
conda install -c pytorch faiss-cpu=1.8.0

# GPU(+CPU)版本
conda install -c pytorch -c nvidia faiss-gpu=1.8.0
```

2. 设置embedding model, generation model, 语料库与对应index文件位置，以得到对应的对象
```python
config_dict = {
    "save_note": "demo",
    "model2path": {"bge": "BAAI/bge-base-en-v1.5", "Qwen2-7B-Instruct": "/data0/models/Qwen2-7B-Instruct"},
    "retrieval_method": "bge",              # 设置embedding model
    "generator_model": "Qwen2-7B-Instruct", # 设置generation model
    "corpus_path": "/path/to/corpus",       # 设置语料库地址
    "index_path": "/path/to/index",         # 设置index文件地址
}

config = Config(config_dict=config_dict)
generator = get_generator(config)
retriever = get_retriever(config)
```

3. 根据用户提问检索相关信息
```python
query = "What position did Ivica Kralj play in professional football?"
retrieved_docs = retriever.search(query, num=topk)
```

4. 构建同时含有用户提问与相关信息的prompt
```python
system_prompt_rag = (
        "You are a friendly AI Assistant."
        "Respond to the input as a friendly AI assistant, generating human-like text, and follow the instructions in the input if applicable."
        "\nThe following are provided references. You can use them for answering question.\n\n{reference}"
    )
base_user_prompt = "{question}"

prompt_template_rag = PromptTemplate(config, system_prompt=system_prompt_rag, user_prompt=base_user_prompt)
input_prompt_with_rag = prompt_template_rag.get_string(question=query, retrieval_result=retrieved_docs)
```

5. 令LLM生成最终结果
```python
response_with_rag = generator.generate(
        input_prompt_with_rag, temperature=temperature, max_new_tokens=max_new_tokens)
```

# 附录
## LlamaIndex Demo Code
```python
import json
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor

# Step 1: 配置embedding model与llm
Settings.embed_model = HuggingFaceEmbedding(model_name="embedding/model/to/use")
Settings.llm = HuggingFaceLLM(model_name="llm/to/use")

# Step 2: 读取数据并构建索引
documents = []
with open("example_data.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        item = json.loads(line)
        documents.append(Document(text=item["contents"], metadata={"doc_id": item["id"]}))

index = VectorStoreIndex.from_documents(documents)
index.storage_context.persist(persist_dir="./demo_index")

# Step 3: 配置RetrieverQueryEngine
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)
response_synthesizer = get_response_synthesizer()
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.7)],
)

# Step 4: 提问并输出结果
query = "Who is Jack Ma?"
nodes = retriever.retrieve(query)
print("\n[Retriever检索结果]:")
for i, node in enumerate(nodes):
    print(f"\n--- Chunk {i+1} ---")
    print(node.get_content())
    print("Doc ID:", node.metadata.get("doc_id"))

from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT

context_str = "\n\n".join([n.get_content() for n in nodes])
final_prompt = DEFAULT_TEXT_QA_PROMPT.format(context_str=context_str, query_str=query)

print("\n[传入LLM的prompt]:")
print(final_prompt)

response = Settings.llm.complete(final_prompt)

print("\n[LLM的回答]:")
print(str(response))
```
## LlamaIndex Evaluation Code
使用本地embedding model + llm在wit数据集上进行测试，统计文本回答的BERTScore和provenance的准确率两个指标，同时保存每个test sample的gt回答、生成回答、举证provenance、BERTScore，注意所有的可指定外部文件均用.jsonl形式。
```python
import os
import json
import torch
from tqdm import tqdm
from bert_score import score as bert_score
from llama_index.core import VectorStoreIndex, Document, Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from transformers import AutoTokenizer, AutoModelForCausalLM

datapool_path = ".jsonl"
eval_path = ".jsonl"
output_path = ".jsonl"
index_dir = "./vec_index"

# ========== Step 1: Model Loading ==========
Settings.embed_model = HuggingFaceEmbedding(model_name="embedding/model/to/use")
Settings.llm = HuggingFaceLLM(model_name="llm/to/use")

# ========== Step 2: Indexing Establishment ==========
if not os.path.exists(index_dir):
    documents = []
    with open(datapool_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            documents.append(Document(text=item[1], metadata={"doc_id": str(item[0])}))  # doc_id unify to str

    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=index_dir)
    print("Vector indexing has been established and stored. ")
else:
    print("Vector indexing already exists. Loading...")
    storage_context = StorageContext.from_defaults(persist_dir=index_dir)
    index = load_index_from_storage(storage_context)

# ========== Step 3: Constructing Retriever Query Engine ==========
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)
response_synthesizer = get_response_synthesizer()
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.7)],
)

# ========== Step 4: Evaluation ==========
total = 0
predictions_list, ground_truth_list, doc_hit_list = [], [], []

with open(eval_path, "r", encoding="utf-8") as f:
    for i, line in tqdm(enumerate(f)):
        sample = json.loads(line)
        query = sample["question"]
        ground_truth = sample["ground_truth"].strip().lower()
        golden_doc_ids = set([str(pid) for pid in sample["provenance"]])  # transform to string set

        response = query_engine.query(query)
        prediction = str(response).strip()
        predictions_list.append(prediction)
        ground_truth_list.append(ground_truth)

        # Evaluate whether the retrieval hits the target document
        retrieved_ids = set([node.metadata.get("doc_id") for node in response.source_nodes])
        if golden_doc_ids == retrieved_ids:
            doc_hit_list.append(True)
        else:
            doc_hit_list.append(False)

        total += 1

# ========== Step 5: Final Output ==========
P, R, F1 = bert_score(predictions_list, ground_truth_list, lang="en", model_type="bert-base-uncased")
print("\nEvaluation Summary:")
print(f"Total Samples: {total}")
print(f"Answer F1 Score: {F1.mean():.2%}")
print(f"Top-k Retrieval Recall: {sum(doc_hit_list) / total:.2%}")

with open(output_path, "w", encoding="utf-8") as fw:
    for i in range(total):
        record = {
            "id": f"WIT_{i}",
            "prediction": predictions_list[i],
            "ground_truth": ground_truth_list[i],
            "doc_hit": doc_hit_list[i],
            "answer_precision": P[i].item(),
            "answer_recall": R[i].item(),
            "answer_f1": F1[i].item()
        }
        fw.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"\nResults saved to{output_path}")
```
Experiment Setting:

Corpus: WIT, MRAMG-Bench

Benchmark: WIT, MRAMG-Bench

Embedding Model: bge-base-1.5-en

Generation LLM: Qwen2.5-7B-Instruct


Evaluation Summary:

Total Samples: 600

Answer F1 Score: 55.41%

Top-k Retrieval Recall: 72.83%

## FlashRAG Demo Code
```python
from flashrag.config import Config
from flashrag.utils import get_retriever, get_generator
from flashrag.prompt import PromptTemplate

config_dict = {
    "save_note": "demo",
    "model2path": {"bge": "BAAI/bge-base-en-v1.5", "Qwen2-7B-Instruct": "/data0/models/Qwen2-7B-Instruct"},
    "retrieval_method": "bge",
    "generator_model": "Qwen2-7B-Instruct",
    "corpus_path": "/data0/yqh/FlashRAG/dataset/pool_list_wit.jsonl",
    "index_path": "/data0/yqh/FlashRAG/dataset/bge_Flat.index",
}

if __name__ == '__main__':
    config = Config("my_config.yaml", config_dict=config_dict)
    generator = get_generator(config)
    retriever = get_retriever(config)

    temperature = 0.7
    topk = 3
    max_new_tokens = 256

    query = "What position did Ivica Kralj play in professional football?"

    system_prompt_rag = (
        "You are a friendly AI Assistant."
        "Respond to the input as a friendly AI assistant, generating human-like text, and follow the instructions in the input if applicable."
        "\nThe following are provided references. You can use them for answering question.\n\n{reference}"
    )
    base_user_prompt = "{question}"

    prompt_template_rag = PromptTemplate(config, system_prompt=system_prompt_rag, user_prompt=base_user_prompt)

    retrieved_docs = retriever.search(query, num=topk)

    for i, doc in enumerate(retrieved_docs):
        print(f"\n[Reference {i+1}]:")
        print(f"id: {doc['id']}")
        print(f"content: {doc['contents'].split('.')[0] + '.'}")

    input_prompt_with_rag = prompt_template_rag.get_string(question=query, retrieval_result=retrieved_docs)
    response_with_rag = generator.generate(
        input_prompt_with_rag, temperature=temperature, max_new_tokens=max_new_tokens
    )[0]
    print("Response with RAG:")
    print(response_with_rag)
```
## FlashRAG Evaluation Code
```python
import os
import json
import torch
from tqdm import tqdm
from bert_score import score as bert_score
from flashrag.config import Config
from flashrag.utils import get_retriever, get_generator
from flashrag.prompt import PromptTemplate

# 配置字典
config_dict = {
    "save_note": "eval",
    "model2path": {"bge": "BAAI/bge-base-en-v1.5", "Qwen2-7B-Instruct": "/data0/models/Qwen2-7B-Instruct"},
    "retrieval_method": "bge",
    "generator_model": "Qwen2-7B-Instruct",
    "corpus_path": "/data0/yqh/FlashRAG/dataset/pool_list_wit.jsonl",
    "index_path": "/data0/yqh/FlashRAG/dataset/bge_Flat.index",
}

# 读取和准备评估数据
datapool_path = config_dict["corpus_path"]
eval_path = "/data0/yqh/FlashRAG/dataset/wit_benchmark.jsonl"
output_path = "/data0/yqh/FlashRAG/dataset/flashrag_wit_eval_output.jsonl"

# 创建存储列表
predictions_list, ground_truth_list, doc_hit_list = [], [], []

# 加载模型和检索器
config = Config("my_config.yaml", config_dict=config_dict)
generator = get_generator(config)
retriever = get_retriever(config)

# 设置生成参数
temperature = 0.7
topk = 3
max_new_tokens = 256

# 定义RAG模板
system_prompt_rag = (
    "You are a friendly AI Assistant. "
    "Respond to the input as a friendly AI assistant, generating human-like text, and follow the instructions in the input if applicable. "
    "The following are provided references. You can use them for answering the question.\n\n{reference}"
)
base_user_prompt = "{question}"
prompt_template_rag = PromptTemplate(config, system_prompt=system_prompt_rag, user_prompt=base_user_prompt)

# ========== Step 1: 检索与生成 ==========
with open(eval_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        print(f"Processing sample {i + 1}")
        sample = json.loads(line)
        query = sample["question"]
        ground_truth = sample["ground_truth"].strip()
        golden_doc_ids = set([str(pid) for pid in sample["provenance"]])  # 转为字符串集合

        # 执行检索
        retrieved_docs = retriever.search(query, num=topk)

        # 构建RAG输入
        input_prompt_with_rag = prompt_template_rag.get_string(question=query, retrieval_result=retrieved_docs)

        # 生成回答
        response_with_rag = generator.generate(
            input_prompt_with_rag, temperature=temperature, max_new_tokens=max_new_tokens
        )[0]

        # 存储预测结果和ground truth
        predictions_list.append(response_with_rag.strip())
        ground_truth_list.append(ground_truth)

        # 评估是否命中目标文档
        retrieved_ids = set([doc["id"] for doc in retrieved_docs])
        if golden_doc_ids & retrieved_ids:
            doc_hit_list.append(True)
        else:
            doc_hit_list.append(False)

# ========== Step 2: 计算BERTScore ==========
P, R, F1 = bert_score(predictions_list, ground_truth_list, lang="en", model_type="bert-base-uncased")

# 输出评估结果
print("\nEvaluation Summary:")
total = len(predictions_list)
print(f"Total Samples: {total}")
print(f"Answer F1 Score: {F1.mean():.2%}")
print(f"Top-k Retrieval Recall: {sum(doc_hit_list) / total:.2%}")

# ========== Step 3: 保存评估结果 ==========
with open(output_path, "w", encoding="utf-8") as fw:
    for i in range(total):
        record = {
            "id": f"WIT_{i}",
            "prediction": predictions_list[i],
            "ground_truth": ground_truth_list[i],
            "doc_hit": doc_hit_list[i],
            "answer_precision": P[i].item(),
            "answer_recall": R[i].item(),
            "answer_f1": F1[i].item()
        }
        fw.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"\nResults saved to {output_path}")
```
Experiment Setting:

Benchmark: WIT, MRAMG-Bench

Embedding Model: bge-base-1.5-en

Generation LLM: Qwen2.5-7B-Instruct


Evaluation Summary:

Total Samples: 600

Answer F1 Score: 70.96%

Top-k Retrieval Recall: 91.33%