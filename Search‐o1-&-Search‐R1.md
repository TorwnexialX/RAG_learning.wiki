# Search-o1
## 〇、环境配置
1. 环境配置：按照原repo指示安装会出现包冲突错误，实测把python版本改成3.10，把vllm版本改成0.7.0后可以安装成功，即在bash中执行如下指令：
```bash
# Create conda environment
conda create -n search_o1 python=3.10
conda activate search_o1

# Install requirements
cd Search-o1
pip install -r requirements.txt
```
此外requirements.txt需要改成如下内容：
```txt
torch==2.5.1
transformers==4.46.1
sentencepiece==0.2.0
vllm == 0.7.0
tqdm==4.67.0
nltk==3.9.1
pyext==0.7
```
2. 数据准备：此处选用数据量相对小，且难度上合适的MATH500数据集，从[官方地址](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/main)下载test.jsonl到"./data/MATH500"中，接着在"./data/data_pre_precess.ipynb"中MATH500部分进行数据预处理
3. 运行模式：代码默认在所有显卡上并行推理，不过有时存在部分显卡占用，或者并行数与llm head数无法整除的情况，此时需要在scripts中对应代码中搜索`tensor_parallel_size`关键词进行手动修改
4. 用较小模型（比如Qwen2.5-1.5B-Instruct）在数据集的test split上运行Direct
```bash
python scripts/run_direct_gen.py \
    --dataset_name math500 \
    --split test \
    --model_path "MODEL_PATH"
```

## 一、三种RAG方式对比 (naive/agent/search_o1)
| RAG Pattern | Description                                                                                                                            |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Naive       | 生成前先 search → fetch pages → 构建 prompt，再一次性让 LLM 生成答案（单轮 RAG）。这种方式的 RAG 只进行一次检索，耗时低，但是没法进行多轮检索。                                         |
| Agent       | 把 search / fetch 当成 tool 让模型以 agent 形式调用，运行时把待执行操作的序列统一列入 pending\_operations\_seq 进行管理，一个 turn 内执行完全部操作后再进行下一次生成                      |
| Search-o1   | 引入了 reason-in-documents 的思想，对于 search + fetch 来的信息，先结合 previous reasoning + current query 进行分析，并且提取其中 relevant and helpful information |

## 二、Agent RAG 工程实现
> Agent RAG在代码"run_rag_agent.py"的Line 376 ~ 568 实现

代码主流程的伪代码如下：
```
while True:
    if 有 pending operations:
        执行 (search / fetch_url)
        continue

    if 需要 LLM 生成:
        run_generation()
        检查生成文本中是否包含 search/url 请求
        -> 是 → 加入 pending_operations
        -> 否 → 标记 finished

    if 所有序列 finished 或 turn 超限:
        break
```
其中用到的关键工程实现：
- 操作调用：对于每一轮循环，要先处理完sequences_with_pending_ops中的操作，再把序列插入sequences_needing_generation进行下一轮生成。其中，pending_ops是通过extract_between()函数提取操作内容。
- 缓存机制：对于search和url_fetch操作，需要先在search_cache、url_cache 查找缓存，没有时再进行search / fetch 操作，避免重复调用外部接口。
## 三、Search-o1 工程实现
> Search-o1的主流程代码在Line 496 ~ 685实现

代码主流程的伪代码如下：
```
while True:
    if 有未完成序列:
        run_generation()

        对每个序列与输出:
            if 检测到 search_query 且未超限且未执行过:
                执行搜索 (用缓存或调用 Bing)
                提取 URL + snippet
                
                准备待处理序列的 query, reasoning steps, relevant info等
            else if 没有 search_query:
                标记 finished
            else:
                加入提示 (搜索超限 / 重复搜索)

        批量抓取未缓存的网页
        整理待处理序列的 relevant info 待之后调用
        
        # 执行 reason-in-documents 的位置
        if 有待处理的序列:
            批量调用 generate_webpage_to_reasonchain_batch，根据 relevant info + query + reasoning steps 进行 in-document-reasoning
            将结果追加到序列

    if 所有序列 finished 或 turn 超限:
        break
```

关键工程实现：
### (A) reason-in-documents所用的生成函数
函数使得LLM根据历史推理步骤prev_reasonings，搜索请求search_queries，检索获得的信息documents进行分析，找到检索信息中对当前推理最相关、最有帮助的部分，作为函数的返回值
```python
def generate_webpage_to_reasonchain_batch(
        original_questions: List[str],
        prev_reasonings: List[str],
        search_queries: List[str],
        documents: List[str],
        dataset_name: str,
        batch_output_records: List[Dict],  # New parameter to collect outputs
        max_tokens: int = 32768,
        coherent: bool = False,
    ) -> List[str]:
        user_prompts = [
            get_webpage_to_reasonchain_instruction(r, sq, doc)
            for r, sq, doc in zip(prev_reasonings, search_queries, documents)
        ]

        prompts = [{"role": "user", "content": up} for up in user_prompts]
        prompts = [tokenizer.apply_chat_template([p], tokenize=False, add_generation_prompt=True) for p in prompts]

        output = llm.generate(
            prompts,
            sampling_params=SamplingParams(
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.05,
            )
        )

        raw_outputs = [out.outputs[0].text for out in output]
        extracted_infos = [extract_answer(raw, mode='infogen') for raw in raw_outputs]

        for i, (p, r, e) in enumerate(zip(prompts, raw_outputs, extracted_infos)):
            batch_output_records.append({
                'prompt': p,
                'raw_output': r,
                'extracted_info': e
            })

        return extracted_infos
```

### (B) 主循环中的 search 操作
1. extract_between(...) 从模型刚输出的 text 里尝试抽取 <|begin_search_query|>...<|end_search_query|> 中间的查询词。
2. endswith(END_SEARCH_QUERY) 用来确保模型已经输出了完整的结束标志（因为生成是流式/分片的）。
3. 检查 MAX_SEARCH_LIMIT 与 executed_search_queries，避免重复或无限检索。
4. 使用 search_cache 避免重复调用 bing；若未缓存则调用 bing_web_search。
5. 抽取 relevant_info（包含 url/snippet），把未 cache 的 URL 加入全局集合 all_urls_to_fetch（用于后续批量抓取）。
6. 把本次序列要批处理的参数加入 batch_* 列表，等会统一交给批量分析函数处理（提高并发利用率）。
```python
# Append generated text to prompt and output
seq['prompt'] += text
seq['output'] += text

# Extract search query
search_query = extract_between(text, BEGIN_SEARCH_QUERY, END_SEARCH_QUERY)

# If a search query is present and needs to be executed
if search_query and seq['output'].rstrip().endswith(END_SEARCH_QUERY):
    if seq['search_count'] < MAX_SEARCH_LIMIT and search_query not in seq['executed_search_queries']:
        # Execute search, use cache if available
        if search_query in search_cache:
            results = search_cache[search_query]
            print(f"Using cached search results for query: \"{search_query}\"")
        else:
            try:
                results = bing_web_search(search_query, bing_subscription_key, bing_endpoint, market='en-US', language='en')
                search_cache[search_query] = results
                print(f"Executed and cached search for query: \"{search_query}\"")
            except Exception as e:
                print(f"Error during search query '{search_query}': {e}")
                search_cache[search_query] = {}
                results = {}

        # Extract relevant information from Bing search results
        relevant_info = extract_relevant_info(results)[:top_k]
        seq['relevant_info'] = relevant_info

        # Extract URLs and snippets
        urls_to_fetch = [it['url'] for it in relevant_info]
        snippets = {info['url']: info['snippet'] for info in relevant_info if 'snippet' in info}

        # Filter URLs that are not cached
        urls_to_fetch_filtered = [u for u in urls_to_fetch if u not in url_cache]
        cached_urls = [u for u in urls_to_fetch if u in url_cache]

        # Store info for batch processing
        for url in urls_to_fetch_filtered:
            all_urls_to_fetch.add(url)
            url_snippets[url] = snippets.get(url, "")

        # prepare truncated prev reasoning for batch generation
        batch_relevant_info.append(relevant_info)
        batch_original_questions.append(seq['item']['Question'])
        batch_prev_reasonings.append(truncated_prev_reasoning)
        batch_search_queries.append(search_query)
        batch_sequences.append(seq)

        # Update counters/flags
        seq['search_count'] += 1
        seq['executed_search_queries'].add(search_query)
```

### (C) 主循环中的 fetch 操作
1. fetch_page_content(list(all_urls_to_fetch)) 做 批量网络抓取并把结果写到 url_cache。同时对抓取失败做基本异常处理（回退成错误字符串）。
2. 每个序列会把对应的 relevant_info（包含 snippet）与抓取到的 url_cache 内容合并，尝试 extract_snippet_with_context（尽量把 snippet 周围重要上下文裁出来避免超长上下文）。
3. 将格式化好的 batch_documents 一并送到 generate_webpage_to_reasonchain_batch(...)，批量调用 LLM ，一次性生成每个检索请求对应的“网页分析”或摘要，提高 LLM 调用效率。
```python
# Batch fetch all URLs at once to optimize speed
if all_urls_to_fetch:
    print(f"Fetching {len(all_urls_to_fetch)} URLs...")
    try:
        fetched_contents = fetch_page_content(
            list(all_urls_to_fetch),
            use_jina=use_jina,
            jina_api_key=jina_api_key,
            # snippets=url_snippets  # Do not pass snippets when updating url_cache directly
        )
        print(f"Fetched {len(fetched_contents)} URLs successfully.")
    except Exception as e:
        print(f"Error during batch URL fetching: {e}")
        fetched_contents = {url: f"Error fetching URL: {e}" for url in all_urls_to_fetch}
    # Update cache with fetched contents
    for url, content in fetched_contents.items():
        url_cache[url] = content

# Format documents per sequence (use snippet/context)
for relevant_info in batch_relevant_info:
    formatted_documents = ""
    for i, doc_info in enumerate(relevant_info):
        raw_context = url_cache.get(url, "")
        success, filtered_context = extract_snippet_with_context(raw_context, doc_info['snippet'], context_chars=max_doc_len)
        if success:
            context = filtered_context
        else:
            context = raw_context[:max_doc_len*2]

        doc_info['context'] = context
        formatted_documents += f"**Web Page {i + 1}:**\n"
        formatted_documents += json.dumps(doc_info, ensure_ascii=False, indent=2) + "\n"

    batch_documents.append(formatted_documents)

# Call LLM in batch to analyze the webpages + produce 'webpage_analyses'
webpage_analyses = generate_webpage_to_reasonchain_batch(
    original_questions=batch_original_questions,
    prev_reasonings=batch_prev_reasonings,
    search_queries=batch_search_queries,
    documents=batch_documents,
    dataset_name=dataset_name,
    batch_output_records=batch_output_records,
    max_tokens=max_tokens,
)
```

### (D) 主循环中reason-in-documents的回填
把批量得到的分析以 BEGIN_SEARCH_RESULT 标记回填，或调用 replace_recent_steps 精确替换之前的 reasoning，这样 LLM 在后续的 run_generation 中会看到“检索到的证据/新步骤”并继续推理回答。
```python
for seq, analysis in zip(batch_sequences, webpage_analyses):
    if isinstance(analysis, str):
        append_text = f"\n\n{BEGIN_SEARCH_RESULT}{analysis}{END_SEARCH_RESULT}\n\n"
        seq['prompt'] += append_text
        seq['output'] += append_text
        seq['history'].append(append_text)
    else:
        append_text = replace_recent_steps(seq['output'], analysis)
        seq['prompt'] += append_text
        seq['output'] += append_text
        seq['history'].append(append_text)
```

# Search-R1
## 〇、环境配置
1. 配置searchr1环境：按照官方README即可
```bash
conda create -n searchr1 python=3.9
conda activate searchr1
# install torch [or you can skip this step and let vllm to install the correct version for you]
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
# install vllm
pip3 install vllm==0.6.3 # or you can install 0.5.4, 0.4.2 and 0.3.1

# verl
pip install -e .

# flash attention 2
pip3 install flash-attn --no-build-isolation
pip install wandb
```
2. 配置retriever环境：按照官方README即可，特别的，若遇到faiss安装失败的情况，实测安装1.9.0版也可以成功，即执行"conda install -c pytorch -c nvidia faiss-gpu=1.9.0"
```bash
conda create -n retriever python=3.10
conda activate retriever

# we recommend installing torch with conda for faiss-gpu
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install transformers datasets pyserini

## install the gpu version faiss to guarantee efficient RL rollout
conda install -c pytorch -c nvidia faiss-gpu=1.8.0
# 安装出现问题则使用 conda install -c pytorch -c nvidia faiss-gpu=1.9.0

## API function
pip install uvicorn fastapi
```

## 一、修改概括
1. "./verl/trainer/main_ppo.py"中增加RewardManager类定义，实现基于规则的reward: Exact Match
2. "./verl/trainer/ppo/ray_trainer.py"修改fit()中的生成步骤，调用 generation_manager.run_llm_loop() 执行多轮生成-搜索-再生成的过程，其具体在"./search_r1/generation.py"中实现

流程上讲，在 VERL 的 PPO rollout 阶段，模型每步生成自由文本：
- 遇到 <search>query</search> 即触发检索，搜索结果以 <information>...<information> 拼回上下文；  
- 遇到 <answer>...</answer> 或达到最大轮数，停止rollout；
- 步骤中生成格式有问题，将“格式有误再次尝试的prompt”拼接入上下文 ；

上下文中的retrieved info被mask起来不参与loss计算，进行最终更新

## 二、主流程 run_llm_loop 代码思路
| 步骤         | 代码位置                                             | 作用                                                                              |
| ---------- | ------------------------------------------------ | ------------------------------------------------------------------------------- |
| 1. 初始化     | 函数入口                                             | 建左右两侧缓存，设 active\_mask 全 True                                                   |
| 2. 单轮生成    | \_generate\_with\_gpu\_padding                   | 对 active 子 batch 调用 LLM 生成序列                                                    |
| 3. 截断动作    | \_postprocess\_responses                         | 只保留第一个 </search> 或 </answer> 之前内容                                               |
| 4. 解析 & 调搜 | execute\_predictions                             | 正则提取 <search>query</search>，批量调 HTTP 搜索，返回 <information>doc1…docK</information> |
| 5. 更新状态    | \_update\_rolling\_state / \_update\_right\_side | 把本轮生成的 token + 搜索结果拼回输入；右侧同时维护 info\_mask（搜索段变 pad\_id）                         |
| 6. 继续/结束   | active\_mask 逻辑                                  | 遇到 <answer> 或 max\_turns 即把对应样本标 False，后续不再送 GPU                                |
| 7. 最终轮     | 循环外额外生成                                          | 给还没 <answer> 的样本最后一次生成机会                                                        |
| 8. 拼接输出    | \_compose\_final\_output                         | left(prompt) + right(生成+mask) 合并成一条长序列，附带 info\_mask 供后续 loss 屏蔽                |

重要变量：
- active_mask：bool 向量，标记哪些样本还需继续生成（生死簿）
- rollings：每轮实时更新，作为上下文提供给下一次 generate_sequences
- original_right_side：仅累加“模型自己写的token”，其中retrieved information被 mask成pad_id，用于最终 PPO 采样
重要函数：
- _generate_with_gpu_padding：若 active 样本数非GPU整除，用第 0 条样本复制凑整，生成完再裁剪，确保分布式不报错
- _process_next_obs：对搜索文本做 tokenize + 长度截断
- tensor_fn.cut_to_effective_len：去掉尾部全pad，减少每次生成输入长度
- info_masked_concatenate_with_padding：在右侧累加时，把搜索段替换成pad_id，生成 info_mask

## 三、Search-Retrieve代码细节
> 由"./search_r1/generation"中的postprocess_predictions进行动作匹配，由batch_search实现检索
1. 对生成文本正则 r'<(search|answer)>(.*?)</\1>' 扫描，一旦匹配 search 即视为搜索动作
2. 批量搜索  
  - 所有 search query 集中成列表 → batch_search() → HTTP POST 到 config.search_url（外部服务）。  
  - 返回 JSON 含 top-k 文档标题+正文 → 格式化为 "Doc1(Title: xxx) content\n..."。
3. 将搜索结果拼接回上下文，同时mask掉retrieved information
  - 搜索结果字符串被 tokenizer 编码为 next_obs_ids；  
  - 与本轮 responses_ids 一起拼到 rollings.batch['input_ids']，形成新的上下文；  
  - 同时 original_right_side['responses_with_info_mask'] 把对应位置填 pad_id，**保证搜索 token 不参与 LM loss**。

## 四、VERL原始框架中的改动
> 主要在"./verl/trainer/ppo/ray_trainer.py" Line 701-751

| 改动前后                   | 行为                                                                                                                     |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Before (VERL原代码)       | 一次 `generate_sequences` 完成整条响应。                                                                                        |
| After (Search-R1更改后代码) | 调用 `generation_manager.run_llm_loop()` 执行多轮生成-搜索-再生成；返回的仍是 DataProto，但内部已含多轮 `<search>`、`<information>`、`<answer>` 标记。 |


### 关键改动
1. 生成入口替换
final_gen_batch_output = generation_manager.run_llm_loop(...)
  - 原actor_rollout_wg.generate_sequences 只负责单轮生成；  
  - 新路径把多轮交互包在一个函数里，对外仍返回完整 token 序列 + log_prob。
2. log_prob 后置计算  
with torch.no_grad():
    output = self.actor_rollout_wg.compute_log_prob(final_gen_batch_output)
    final_gen_batch_output = final_gen_batch_output.union(output)
  - 多轮轨迹已拼成一条长序列，统一补算一次log_prob，与单轮路径接口保持一致，PPO loss 无需改动。
4. repeat & union 保持原样  
  - repeat_times=self.config.actor_rollout_ref.rollout.n 继续生效，搜索-多轮轨迹也会被重复 n 次，保证 PPO 批次大小。