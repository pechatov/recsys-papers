# RecSys: разбор подборок после 16 сентября 2026 года

Проверены сохранённые подборки W38, W39, W45, W46, W48 и месячная за 1 октября — 1 ноября. Это сводка уже собранных материалов, не новый поиск за весь период. W40–W44 и W47 не дали отдельных недельных подборок; октябрь представлен месячным запуском. W37 не включена: её уже согласовали 16 сентября.

Критерий включения: метод или содержательная оценка генеративных рекомендаций или генеративного поиска, Semantic IDs, токенизации/индексации объектов либо рекомендателя на LLM. Генерация только заголовка, обычный поиск без генеративного ретривера и использование LLM лишь для аугментации не считались достаточными.

Сверка с тематическим каталогом и его саммари: нормализованное название, каноническая ссылка, arXiv ID и DOI; также проверены открытые PR #16 и #20. Архив докладов конференций — отдельный раздел сайта.

Всего рассмотрено **139** записей. В PR включено **124**; итоговый размер каталога — **571**.

| Решение | Число |
|---|---:|
| Включена | 124 |
| Не включена | 15 |

## Единый список

1. [Bypassing inference bottlenecks: Accelerating complex AI search with Retrieve-for-Train](https://research.google/blog/bypassing-inference-bottlenecks-accelerating-complex-ai-search-with-retrieve-for-train/) — **Не включена** (2026-W38 №1, 2026-09-15).
   R4T ускоряет многозапросный поиск наборов по общему запросу; fashion- и music-наборы не превращают его в персонализированную рекомендацию или генерацию item ID.
2. [LIGE-GR: A Smooth Leap from Ranking to Generative Recommendation in the LLM Era](https://arxiv.org/abs/2609.18148) — **Включена** (2026-W38 №2, 2026-09-16).
   Генерация и оценка целых списков над существующим pointwise-стеком; эффект измерен на Instagram Reels и Facebook Video. Аффилиации: Meta Platforms, Inc..
3. [ReliGRec: Reliability-Oriented LLM-Based Generative Recommendation via User-Risk-Aware Prompt Routing](https://arxiv.org/abs/2609.16560) — **Включена** (2026-W38 №3, 2026-09-15).
   Слабая прокси-оценка риска управляет выбором промпта при генерации SID; отдельно исследуется компромисс качества и стоимости. Аффилиации: Central South University; Beihang University; South China University of Technology.
4. [Self-Evolving Memory for Generative Recommendation](https://arxiv.org/abs/2609.15598) — **Включена** (2026-W38 №4, 2026-09-14).
   Разреженная память в авторегрессионном рекомендателе изолирует несовпадающие сдвиги предпочтений при непрерывной адаптации. Аффилиации: National University of Singapore; Meta AI.
5. [Scaling Articulated Rationales for MLLM-based Recommendation](https://arxiv.org/abs/2609.17639) — **Включена** (2026-W38 №5, 2026-09-15).
   SARA масштабирует положительные и отрицательные текстовые объяснения предпочтений и использует их в ранжировании Kuaishou Live с онлайн-оценкой. Аффилиации: Kuaishou Technology.
6. [Generate to Explore, Select to Exploit: Aligning LLM-based Headline Generation with Personalized Recommendation](https://arxiv.org/abs/2609.15094) — **Не включена** (2026-W38 №6, 2026-09-14).
   LLM и селектор персонализируют заголовок уже выбранного материала, а не генерируют или ранжируют рекомендуемые объекты.
7. [LazFormer: Scaling Transformers for Industrial Recommendation via Transferable Generative Pre-training](https://arxiv.org/abs/2609.14978) — **Не включена** (2026-W38 №7, 2026-09-14).
   Авторегрессия используется для предобучения на последовательных признаках; в продакшен-архитектуре предмет работы — перенос параметров в обычный ранкер, а не LLM-рекомендация или генерация объектов.
8. [Re2A: Situated Conversational Recommendation via Rubric-based Preference Reasoning and Alignment](https://arxiv.org/abs/2609.18249) — **Включена** (2026-W38 №8, 2026-09-16).
   Re2A выводит предпочтения из диалога и наблюдаемой сцены, затем генерирует рекомендации с учётом обоих источников. Аффилиации: The Hong Kong Polytechnic University; Sichuan University; The Chinese University of Hong Kong.
9. [Reproducing Transparent and Scrutable Recommendations: Exploring Open-Weight Models via Natural-Language User Profiles](https://arxiv.org/abs/2609.19831) — **Включена** (2026-W38 №9, 2026-09-17).
   Репликация проверяет управляемость LLM-рекомендаций: правки текстового профиля сдвигают оценки, но не меняют порядок при регрессионной цели. Аффилиации: Department of Informatics, University of Zurich.
10. [Evaluating Brand Retrieval and Ranking in Large Language Model Recommendations](https://arxiv.org/abs/2609.16304) — **Включена** (2026-W38 №10, 2026-09-14).
   Предлагает оценивать открытые рекомендации брендов через независимый пул, многократную выборку и метрики вероятности попадания и позиции. Аффилиации: Northwestern University; Boston University.
11. ["If I Had to Buy Just ONE: Galaxy S26 Ultra": Auditing AI-Generated Product Recommendations](https://arxiv.org/abs/2609.18729) — **Включена** (2026-W38 №11, 2026-09-16).
   Аудит товарных рекомендаций показывает нестабильность советов и источников и проверяет, насколько API отражает пользовательские интерфейсы. Аффилиации: Maastricht University; Utrecht University; University of Zurich.
12. [Understanding AI Provider Recommendations in Local Service Markets](https://arxiv.org/abs/2609.18341) — **Включена** (2026-W38 №12, 2026-09-16).
   Аудит локальных рекомендаций проверяет поставщиков по реестрам и показывает, как веб-поиск меняет достоверность и географический охват. Аффилиации: New York University Abu Dhabi.
13. [Whom Do AI Agents Work For? Role Assignment Induces Sponsorship Bias in LLM Recommenders](https://arxiv.org/abs/2609.17989) — **Включена** (2026-W38 №13, 2026-09-16).
   Контролируемый аудит показывает, что LLM-агент слабее штрафует спонсорское размещение, когда представляет платформу, а не покупателя. Аффилиации: Desautels Faculty of Management, McGill University.
14. [From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2609.29983) — **Включена** (2026-W39 №1, 2026-09-24).
   Замороженный ретривер отдельно проверяет гипотезы об интересах и назначает сигнал обучения тем фрагментам рассуждения, которые находят целевой объект. Аффилиации: Emory University; Microsoft; Cornell University.
15. [Learning Better Reasoning for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2609.29973) — **Включена** (2026-W39 №2, 2026-09-24).
   Evo-Rec отбирает рассуждения по предсказанию целевого объекта и оптимизирует SID-генерацию с каталоговыми ограничениями и ранговой наградой. Аффилиации: Emory University; Microsoft; Cornell University.
16. [LSF-SR: Latent Semantic Fusion for Sequential Recommendation via Flow-based Conditional Variational Autoencoders](https://arxiv.org/abs/2609.29815) — **Не включена** (2026-W39 №3, 2026-09-24).
   Условный VAE объединяет фиксированные LLM-семантические признаки с ID-эмбеддингами для обычной последовательной рекомендации; нет генерации объектов или семантического индексирования.
17. [X-Rec Technical Report](https://arxiv.org/abs/2609.29180) — **Включена** (2026-W39 №4, 2026-09-24).
   X-Rec генерирует представления следующего объекта для ANN как прямую альтернативу SID-авторегрессии; есть сравнение пропускной способности и внедрение в TikTok. Аффилиации: TikTok Data — Content Intelligence и Feed Quality; индивидуальная привязка аффилиаций к авторам в первоисточнике не указана.
18. [Cross-Country Code-Mixing for Generative Recommendation](https://arxiv.org/abs/2609.28972) — **Включена** (2026-W39 №5, 2026-09-24).
   CMRec строит общий кодбук рынков и смешивает последовательности на уровне токенов, чтобы переносить сигнал между раздельными каталогами; есть A/B-тест. Аффилиации: Alibaba International Digital Commerce Group.
19. [OneTrans-V2: Unifying Retrieval, Pre-rank, and Fine-rank with One Transformer in Industrial Recommender](https://arxiv.org/abs/2609.28589) — **Включена** (2026-W39 №6, 2026-09-23).
   OneTrans-V2 объединяет retrieval и обе стадии ранжирования и генерирует объекты с условием на префикс решения; опубликованы метрики промышленного внедрения. Аффилиации: ByteDance Global E-Commerce Recommendation Foundation Team; индивидуальная разбивка аффилиаций не указана.
20. [When LLM-Based User Profiling Adds Value in Production Streaming Recommendation](https://arxiv.org/abs/2609.27183) — **Включена** (2026-W39 №7, 2026-09-23).
   Факторное сравнение LLM-профилей и агрегации эмбеддингов с разделением истории и без него помогает понять, для каких пользователей оправдана более дорогая схема. Аффилиации: DePaul University; Comcast Technology AI.
21. [Robust Fusion of Semantic and Behavioural Signals for LLM Reranking in Personalised Search](https://arxiv.org/abs/2609.25825) — **Не включена** (2026-W39 №8, 2026-09-22).
   Парное обучение с QSS и без него повышает устойчивость LLM-ранкера персонализированного поиска, но работа измеряет обработку поискового запроса, а не рекомендации или генерацию item ID.
22. [A Behavioral Trait Leaks into Preferences: Diagnosing Trait Interference in LLM User Simulators](https://arxiv.org/abs/2609.25572) — **Включена** (2026-W39 №9, 2026-09-22).
   Проверяет валидность оценки рекомендаций LLM-симулятором: высокая заданная активность искажает предпочтения и завышает удовлетворённость. Аффилиации: KAIST.
23. [ReFilter: Bridging Embeddings and LLM Filtering for Similar Mobile App Retrieval](https://arxiv.org/abs/2609.25306) — **Не включена** (2026-W39 №10, 2026-09-21).
   LLM фильтрует пары приложений по функциональному сходству после поиска по эмбеддингам; это поиск аналогов без моделирования предпочтений или генерации идентификаторов.
24. [What Makes a Good Semantic ID for Generative Recommendation? A Reproducibility Study](https://arxiv.org/abs/2609.24430) — **Включена** (2026-W39 №11, 2026-09-21).
   Контролируемое сравнение SID показывает, что ни длина кода, ни равномерность кодбука сами по себе не предсказывают качество рекомендаций. Аффилиации: Shandong University; University of Glasgow; Leiden University.
25. [PinGER: Token-Efficient Generative Retrieval with Semantic IDs](https://arxiv.org/abs/2610.33435) — **Включена** (monthly-2026-10-01_2026-11-01 №1, 2026-10-24).
   Промышленный генеративный ретривер Pinterest сохраняет SID на выходе, сжимая историю до одного входного токена на пин. Аффилиации: Pinterest.
26. [PailitaoMMSearch2.0 Technical Report: Scaling Generative Retrieval to Unified End-to-End Multimodal Search](https://arxiv.org/abs/2610.36958) — **Включена** (monthly-2026-10-01_2026-11-01 №2, 2026-10-27).
   Модель напрямую генерирует SID товара по изображению и текстовой инструкции; это генеративный поиск по каталогу, а не общее мультимодальное понимание. Аффилиации: Taobao & Tmall Group of Alibaba.
27. [Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction](https://arxiv.org/abs/2610.15864) — **Включена** (monthly-2026-10-01_2026-11-01 №3, 2026-10-11).
   Промышленное сравнение авторегрессионной генерации SID и параллельного предсказания кодов в одной рекомендательной LLM. Аффилиации: Netflix Personalization Foundations Team.
28. [SLIDE: Search-to-List Item Distillation for Single-Rollout Generative Retrieval](https://arxiv.org/abs/2610.34764) — **Включена** (monthly-2026-10-01_2026-11-01 №4, 2026-10-26).
   Офлайн beam search учителя дистиллируется в студента, генерирующего весь список SID одной жадной траекторией. Аффилиации: Zhejiang University; Taobao & Tmall Group of Alibaba.
29. [Rethinking Semantic ID Construction for Generative Recommendation: SimHash with Parallel Decoding and Semantic Alignment](https://arxiv.org/abs/2610.07402) — **Включена** (monthly-2026-10-01_2026-11-01 №5, 2026-10-05).
   Проверяет, как сочетание токенизатора, декодера и семантического выравнивания определяет качество хешированных SID. Аффилиации: University of Illinois Chicago; Amazon.
30. [Don't Rewrite the SID Map: Topology Preservation for Generative Retrieval in Dynamic E-Commerce Search](https://arxiv.org/abs/2610.26105) — **Включена** (monthly-2026-10-01_2026-11-01 №6, 2026-10-19).
   На динамическом каталоге измеряет ущерб от переназначения SID и проверяет обновление индекса без перекодирования старых товаров. Аффилиации: Taobao & Tmall Group of Alibaba; Nankai University; University of Science and Technology of China.
31. [Towards Reliable, Scalable, and Value-Aligned Generative Recommendation for Large-Scale Advertising](https://arxiv.org/abs/2610.38378) — **Включена** (monthly-2026-10-01_2026-11-01 №7, 2026-10-28).
   Реклама — область применения: основной вклад в назначение SID, масштабирование генератора и отбор кандидатов при декодировании. Аффилиации: Kuaishou Technology.
32. [Neither Black nor White: Balancing Semantic and Collaborative Signals with Graph-Informed Semantic IDs (GrIS)](https://arxiv.org/abs/2610.01533) — **Включена** (monthly-2026-10-01_2026-11-01 №8, 2026-10-01).
   Формулирует построение SID как иерархическое разбиение графа, объединяющее контент объектов и коллаборативные связи. Аффилиации: Huawei Ireland Research Centre.
33. [LESSRec: Level-Specific History Modeling for Semantic ID-Based Recommendation](https://arxiv.org/abs/2610.37286) — **Включена** (monthly-2026-10-01_2026-11-01 №9, 2026-10-27).
   Исследует, какие уровни SID истории нужны для предсказания очередного кода, и проверяет отдельные каналы внимания. Аффилиации: Chongqing University; Griffith University.
34. [OneLatent: Latent Reasoning for Efficient Foundation Recommendation Models](https://arxiv.org/abs/2610.30675) — **Включена** (monthly-2026-10-01_2026-11-01 №10, 2026-10-22).
   Заменяет явные рассуждения обучаемыми латентными токенами именно в рекомендательной модели, оценивая качество SID и пропускную способность. Аффилиации: Kuaishou Technology.
35. [REGER: Modeling inter-item Relations with Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2610.37584) — **Включена** (monthly-2026-10-01_2026-11-01 №11, 2026-10-27).
   Встраивает межобъектные связи в предобучение, внимание к истории и дистилляцию условных распределений по префиксам SID. Аффилиации: University of Electronic Science and Technology of China.
36. [MuSID-KD: Multigranularity Knowledge Distillation for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2610.35218) — **Включена** (monthly-2026-10-01_2026-11-01 №12, 2026-10-26).
   Дистилляция специально учитывает группы кандидатов с общим SID-префиксом и вклад каждого уровня в итоговое ранжирование. Аффилиации: East China Normal University; Fudan University.
37. [Knowledge Distillation across Item and Code Spaces for Parallel Generative Recommendation](https://arxiv.org/abs/2610.32943) — **Включена** (monthly-2026-10-01_2026-11-01 №13, 2026-10-23).
   Переносит распределения последовательного учителя в параллельный SID-генератор без изменения схемы декодирования. Аффилиации: The Hong Kong University of Science and Technology; University of Science and Technology of China.
38. [HASTE: Hierarchical and Attribute-aware Supervision for Generative Recommendation](https://arxiv.org/abs/2610.17368) — **Включена** (monthly-2026-10-01_2026-11-01 №14, 2026-10-12).
   Добавляет надзор по уровням SID и атрибутам товара и измеряет его влияние на сходимость и рекомендации редких объектов. Аффилиации: Glance.
39. [Revisiting Generative vs. Dense Retrieval: A Static Value Prior Reverses the Gap](https://arxiv.org/abs/2610.19065) — **Включена** (monthly-2026-10-01_2026-11-01 №15, 2026-10-13).
   Прямая проверка SID-ретривера против плотного поиска, показывающая зависимость вывода от метрики и статического приора. Аффилиации: Shopify; University of Toronto.
40. [Merge and Branch: Efficient Tree-Structured Supervised Fine-Tuning of LLMs for Recommendation](https://arxiv.org/abs/2610.37973) — **Включена** (monthly-2026-10-01_2026-11-01 №16, 2026-10-27).
   Древовидное SFT переиспользует один сжатый контекст истории для нескольких целевых SID, включая оптимизацию ограниченного декодирования. Аффилиации: Georgia Institute of Technology.
41. [Generative Recommenders Forget the Long Tail: Restoring Memorization in Retrieval and Ranking](https://arxiv.org/abs/2610.29298) — **Включена** (monthly-2026-10-01_2026-11-01 №17, 2026-10-21).
   Разделяет две потери длинного хвоста в SID-ретривере: отсечение кандидатов в beam search и занижение их позиций при ранжировании. Аффилиации: University of Science and Technology of China; независимый исследователь.
42. [Neighborhood-Aware Unlearning for Generative Recommendation](https://arxiv.org/abs/2610.27232) — **Включена** (monthly-2026-10-01_2026-11-01 №18, 2026-10-19).
   Прямой аудит SID-рекомендателей: удаление взаимодействий может ухудшить рекомендации соседних объектов без заметной потери глобального качества. Аффилиации: BIFOLD; TU Berlin; University of Amsterdam.
43. [Adapting Generative Recommenders for Multi-Turn Interaction](https://arxiv.org/abs/2610.08136) — **Включена** (monthly-2026-10-01_2026-11-01 №19, 2026-10-06).
   Адаптирует генеративного рекомендателя к многоходовой коррекции: модель учится решать, когда рекомендовать, и учитывать историю вместе с диалогом. Аффилиации: National Taiwan University; Johns Hopkins University.
44. [Reasoning with Evidence, Not Merely Rationales: Verifiable Preference Proofs for LLM-Based Recommendation](https://arxiv.org/abs/2610.02968) — **Включена** (monthly-2026-10-01_2026-11-01 №20, 2026-10-02).
   LLM рекомендует по проверяемым утверждениям о предпочтениях; маскирование свидетельств и удаление утверждений проверяют их связь с историей и влияние на ранжирование. Аффилиации: Yonsei University; Kyungpook National University; Sungkyunkwan University.
45. [AGR: Agentic Generative Retrieval with Tool-Augmented Search](https://arxiv.org/abs/2610.26831) — **Включена** (monthly-2026-10-01_2026-11-01 №21, 2026-10-19).
   Вызовы инструментов встроены в генерацию SID и запрашивают признаки для выбора ветви; это не общий агентный поиск или RAG. Аффилиации: Fudan University; Kuaishou Technology; независимый исследователь.
46. [Computed, not Memorized: Bit-Factorized Identifiers for Efficient Generative Retrieval](https://arxiv.org/abs/2610.17467) — **Включена** (monthly-2026-10-01_2026-11-01 №22, 2026-10-12).
   Предлагает факторизованные числовые DocID, позволяющие генеративному ретриверу оценивать новые документы без обновления модели. Аффилиации: Leiden University; Shandong University; Radboud University.
47. [Octen-WebGR: Scaling Generative Retrieval to 200 Million Web Pages](https://arxiv.org/abs/2610.35256) — **Включена** (monthly-2026-10-01_2026-11-01 №23, 2026-10-26).
   Несмотря на веб-поисковую задачу, ретривер действительно генерирует идентификаторы для индекса из 201 млн страниц. Аффилиации: Не удалось установить по доступному первоисточнику.
48. [Do Multilingual Encoders Produce Language-Consistent Semantic IDs?](https://arxiv.org/abs/2610.01139) — **Включена** (monthly-2026-10-01_2026-11-01 №24, 2026-10-01).
   Контролируемый аудит измеряет устойчивость SID товара к переводу и отделяет изменение эмбеддинга от эффекта квантования. Аффилиации: Amazon; Rutgers University.
49. [Evolving Semantic Indexes for Generative Retrieval](https://arxiv.org/abs/2610.28568) — **Включена** (monthly-2026-10-01_2026-11-01 №25, 2026-10-20).
   LLM используется для поиска программ построения SID и разрешения коллизий; работа отдельно проверяет, когда оценки малого ретривера переносятся на целевой. Аффилиации: Santa Clara University; Coupang.
50. [Disentangling Paradigm, Identifier, and Decoding in Generative Retrieval](https://arxiv.org/abs/2610.08716) — **Включена** (monthly-2026-10-01_2026-11-01 №26, 2026-10-06).
   Контролируемое сравнение раздельно меняет парадигму, DocID и декодирование в моделях, генерирующих идентификаторы документов. Аффилиации: Artefact Research Center.
51. [WeGR: Towards Unified Generative Retrieval via Behavior-aware Tokenization and Preference Alignment](https://arxiv.org/abs/2610.16979) — **Включена** (monthly-2026-10-01_2026-11-01 №27, 2026-10-12).
   Промышленный генеративный поиск сочетает коллаборативный SID-токенизатор с обучением на вознаграждениях от префикса до полного объекта. Аффилиации: Не удалось установить по доступному первоисточнику.
52. [SPAR: Stepwise Personalized Autoregressive Recommendation with Prefix-Balanced Semantic IDs](https://arxiv.org/abs/2610.27898) — **Включена** (monthly-2026-10-01_2026-11-01 №28, 2026-10-20).
   Предлагает префиксно-зависимую персонализацию каждого решения декодера и балансировку нагрузки между ветвями SID. Аффилиации: University of Electronic Science and Technology of China; University of Science and Technology of China; HUJING Digital Media & Entertainment Group; Southwest Jiaotong University.
53. [SPRIG: Semantic-ID-enhanced Paths for Knowledge Graph-based Generative Recommendation](https://arxiv.org/abs/2610.06590) — **Включена** (monthly-2026-10-01_2026-11-01 №29, 2026-10-05).
   Генерация путей графа знаний завершается контентными SID объектов; это прямая интеграция двух подходов к рекомендациям. Аффилиации: Johannes Kepler University; Albatross AI; Criteo AI Lab; Linz Institute of Technology.
54. [Beyond Semantic IDs: Finite-Beam Reachability and Continuous-Query Generation in Generative Recommendation](https://arxiv.org/abs/2610.12977) — **Включена** (monthly-2026-10-01_2026-11-01 №30, 2026-10-09).
   Хотя альтернативный выход непрерывен, работа прямо проверяет ограничение достижимости SID при конечном beam search и сравнивает интерфейсы вывода. Аффилиации: Не удалось установить по доступному первоисточнику.
55. [Reasoning Reranking with Semantic IDs as the Sole Item Representation](https://arxiv.org/abs/2610.22797) — **Включена** (monthly-2026-10-01_2026-11-01 №31, 2026-10-16).
   Контролируемый тест LLM-переранжирования по одним SID выявляет копирование входного порядка и отделяет качество ранжирования от точности описаний. Аффилиации: Google; University of Toronto.
56. [Structure-Aligned History Learning with Subspace-Structured Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2610.25093) — **Включена** (monthly-2026-10-01_2026-11-01 №32, 2026-10-18).
   Многоуровневый SID-квантователь задаёт структуру, по которой генеративная модель учится восстанавливать историю взаимодействий. Аффилиации: Chongqing University; China Telecom Artificial Intelligence Technology (Beijing) Co. Ltd; Institute of Automation, Chinese Academy of Sciences; University of Science and Technology Beijing; Unisound AI; Tianjin University; Minzu University of China; The Hong Kong Polytechnic University; независимый исследователь; Shandong Computer Science Center.
57. [A Systematic Study of Semantic ID Spaces for Generative Information Retrieval](https://arxiv.org/abs/2610.08732) — **Включена** (monthly-2026-10-01_2026-11-01 №33, 2026-10-06).
   Систематически сравнивает дизайн числовых DocID и внутренние метрики их качества для генеративного поиска документов. Аффилиации: Artefact Research Center; LERIA, Angers University.
58. [Generate What You Can Trust: Content Credibility in Generative Recommenders](https://arxiv.org/abs/2610.05670) — **Включена** (monthly-2026-10-01_2026-11-01 №34, 2026-10-05).
   Достоверность встроена непосредственно в SID-токенизацию и диффузионную генерацию рекомендаций, а не вынесена в общий классификатор контента. Аффилиации: Data Science Institute, University of Technology Sydney; New York University Abu Dhabi.
59. [The Vocabulary Is Already Here: Adapting Pretrained Interpretable Features for Generative Recommendation](https://arxiv.org/abs/2610.36763) — **Включена** (monthly-2026-10-01_2026-11-01 №35, 2026-10-27).
   Переиспользует индексы и активации интерпретируемых признаков как компактный словарь SID и связывает их с оценками кандидатов. Аффилиации: Central South University; The Hong Kong University of Science and Technology (Guangzhou); Hong Kong Polytechnic University; Queen Mary University of London; Microsoft.
60. [When Diffusion Recommenders Stop Sampling: Preserving Generative Diversity](https://arxiv.org/abs/2610.36954) — **Включена** (monthly-2026-10-01_2026-11-01 №36, 2026-10-27).
   DARTS моделирует распределение следующего объекта через латентную диффузию и проверяет разнообразие генерации и качество ранжирования. Это прямой вклад в генеративные рекомендации, даже без SID. Аффилиации: Criteo AI Lab; Sorbonne Université; CNRS; ISIR.
61. [UniSGR-V2: Stepwise Target-Side Feature Anticipation and Crossing for Generative Recommendation](https://arxiv.org/abs/2610.16132) — **Включена** (monthly-2026-10-01_2026-11-01 №37, 2026-10-12).
   Восстанавливает признаки ещё не выбранного товара на каждом шаге генерации SID и использует их одновременно для декодирования и ранжирования. Аффилиации: Alibaba International Digital Commerce Group.
62. [OneChord: Distill What You Rank, Recommend in One Pass](https://arxiv.org/abs/2610.25805) — **Включена** (monthly-2026-10-01_2026-11-01 №38, 2026-10-19).
   Один и тот же каталоговый скоринг из SID и item-matching обучается, дистиллируется и применяется при однопроходном выводе. Аффилиации: University of Chinese Academy of Sciences.
63. [Separating Thinking from Spelling for Efficient Generative Recommendation](https://arxiv.org/abs/2610.32980) — **Включена** (monthly-2026-10-01_2026-11-01 №39, 2026-10-23).
   Разделяет вычисление представления истории и генерацию SID: ограниченный beam search выполняет лёгкий декодер вместо тяжёлого бэкбона. Аффилиации: Не удалось установить по доступному первоисточнику.
64. [Exploring the Design Space of Permutation Diffusion LLMs](https://arxiv.org/abs/2610.20635) — **Не включена** (monthly-2026-10-01_2026-11-01 №40, 2026-10-01).
   Основной вклад — общая генерация перестановок диффузионными LLM. Переранжирование готовых наборов в Amazon служит тестовой задачей; работа не изучает генеративный ретривал, представление объектов или моделирование предпочтений.
65. [R2QRec: Learning Recommendation Queries from Retrieval Feedback](https://arxiv.org/abs/2610.39984) — **Включена** (monthly-2026-10-01_2026-11-01 №41, 2026-10-29).
   Метод учит генерировать запросы для персональных рекомендаций по рангу целевых объектов, не переобучая поисковый индекс. Аффилиации: Kuaishou Technology; Hong Kong Baptist University.
66. [Category-Anchored Large Language Models for Next POI Recommendation](https://arxiv.org/abs/2610.39518) — **Включена** (monthly-2026-10-01_2026-11-01 №42, 2026-10-29).
   LLM выводит категорию следующего посещения, а история и предпочтения привязывают этот прогноз к конкретным местам. Аффилиации: Harbin Institute of Technology, Shenzhen; City University of Hong Kong.
67. [RoFiGR: Coarse Routing, Fine Refinement via Level-Adaptive Distillation in Multimodal Generative Recommendation](https://arxiv.org/abs/2610.39470) — **Включена** (monthly-2026-10-01_2026-11-01 №43, 2026-10-29).
   Работа улучшает построение и генерацию иерархических мультимодальных SID, снижая число ошибок на ранних уровнях. Аффилиации: Beijing University of Posts and Telecommunications; Kuaishou Technology.
68. [UGR: Unified Generative Ranking for Heterogeneous E-commerce Recommendation](https://arxiv.org/abs/2610.39426) — **Включена** (monthly-2026-10-01_2026-11-01 №44, 2026-10-29).
   Авторегрессионная модель генерирует порядок органических и рекламных кандидатов в единой выдаче; есть промышленный A/B-тест. Аффилиации: Alibaba Group.
69. [Federated Recommender Agents](https://arxiv.org/abs/2610.39289) — **Включена** (monthly-2026-10-01_2026-11-01 №45, 2026-10-29).
   Ключевой вклад — обмен обобщёнными рассуждениями между рекомендательными LLM-агентами без централизации пользовательских историй. Аффилиации: Pohang University of Science and Technology; Sungkyunkwan University.
70. [PFA: Attention Can Be Progressively Focused in Long-Sequence Generative Recommendation](https://arxiv.org/abs/2610.39273) — **Включена** (monthly-2026-10-01_2026-11-01 №46, 2026-10-29).
   Ускоряет декодирование генеративных рекомендаций на длинных историях, переиспользуя оценки значимости токенов между шагами. Аффилиации: Alibaba International Digital Commerce Group; Zhejiang University.
71. [Statistical Detection of Positional Bias in LLM-Based Recommender Systems: Methodologies and Empirical Evidence](https://arxiv.org/abs/2610.37962) — **Включена** (monthly-2026-10-01_2026-11-01 №47, 2026-10-27).
   Прямой статистический аудит зависимости top-1 рекомендации LLM от порядка кандидатов на контролируемом товарном стенде. Аффилиации: University of Granada; Andalusian Institute of Data Science and Computational Intelligence (DaSCI).
72. [RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport](https://arxiv.org/abs/2610.37281) — **Включена** (monthly-2026-10-01_2026-11-01 №48, 2026-10-27).
   Самодистилляция распределяет награду по токенам генеративного рекомендателя с учётом траекторий похожих пользователей. Аффилиации: Nagoya University; Shenzhen University; Sichuan Agricultural University; Guangdong Laboratory of Artificial Intelligence and Digital Economy; Tongji University.
73. [Modeling Preference Dependencies with Directed Acyclic Graphs for Narrative-Driven Recommendation](https://arxiv.org/abs/2610.37280) — **Включена** (monthly-2026-10-01_2026-11-01 №49, 2026-10-27).
   Граф явно моделирует зависимости между предпочтениями в свободном запросе и управляет сбором свидетельств и выбором рекомендаций. Аффилиации: Institute of Information Engineering, Chinese Academy of Sciences; University of Chinese Academy of Sciences; The University of Melbourne; независимый исследователь.
74. [KL-MOPD: Discrepancy-Aware Multi-Objective On-Policy Distillation for Generative Recommendation](https://arxiv.org/abs/2610.36973) — **Включена** (monthly-2026-10-01_2026-11-01 №50, 2026-10-27).
   Токенная дистилляция согласует цели клика и конверсии при генерации SID; подход проверен в том числе онлайн. Аффилиации: Zhejiang University; Alibaba Group.
75. [JevRec: Linguistic Encoding with Jev-like Decision Modeling for LLM-based Generative Recommendation](https://arxiv.org/abs/2610.36937) — **Включена** (monthly-2026-10-01_2026-11-01 №51, 2026-10-27).
   Предлагает переменную длину идентификаторов: короткие коды для популярных объектов и более подробные для длинного хвоста. Аффилиации: Zhejiang University.
76. [Latent Residual Reasoning for Ranking in Generative Recommendation](https://arxiv.org/abs/2610.36890) — **Включена** (monthly-2026-10-01_2026-11-01 №52, 2026-10-27).
   ID-модель уточняет оценки кандидатов серией латентных поправок; есть как офлайн-оценка, так и онлайн A/B-тест. Аффилиации: University of Science and Technology of China; Meituan; Renmin University of China; The Hong Kong Polytechnic University; Academy of Cyber.
77. [CRIM: Composable and Reusable Item Memory for Efficient Personalized Retrieval](https://arxiv.org/abs/2610.35323) — **Включена** (monthly-2026-10-01_2026-11-01 №53, 2026-10-26).
   Переиспользуемые непрерывные представления объектов сокращают стоимость LLM-поиска по пользовательской истории, в том числе в рекомендациях. Аффилиации: Tsinghua University; Alibaba International Digital Commerce Group.
78. [DPE-Rec: Diversity-Preserving and Efficient Diffusion Language Model Recommendation for Bundle Construction](https://arxiv.org/abs/2610.34700) — **Включена** (monthly-2026-10-01_2026-11-01 №54, 2026-10-26).
   Диффузионная языковая модель генерирует недостающие объекты неупорядоченного набора, улучшая разнообразие и скорость декодирования. Аффилиации: Arizona State University; Stevens Institute of Technology.
79. [LoopGR: Parameter-Efficient Scaling for Generative Recommendation via Recurrent Depth](https://arxiv.org/abs/2610.34157) — **Включена** (monthly-2026-10-01_2026-11-01 №55, 2026-10-25).
   Исследует рекуррентную глубину как способ масштабировать генеративный рекомендатель без пропорционального роста числа параметров. Аффилиации: Sun Yat-sen University; Platform and Content Group, Tencent.
80. [Decision-Native Recommendation with Large Language Models](https://arxiv.org/abs/2610.34124) — **Включена** (monthly-2026-10-01_2026-11-01 №56, 2026-10-25).
   LLM оценивает кандидатов напрямую, без текстовой генерации; работа проверяет устойчивость к перестановке и полезность оценок уверенности. Аффилиации: University of Science and Technology of China; независимый исследователь.
81. [From Item Scores to Semantic Tokens: Test-Time Collaborative Adaptation for Generative Recommendation](https://arxiv.org/abs/2610.32098) — **Включена** (monthly-2026-10-01_2026-11-01 №57, 2026-10-23).
   Коллаборативные оценки влияют на выбор общих SID-префиксов до отсечения ветвей без переобучения генератора. Аффилиации: Shenzhen Technology University; McGill University; Shenzhen University.
82. [Decision4Rec: A Jev-Inspired Framework of Decision Models on Knowledge and Active Graphs for Multi-Agent Recommender Systems](https://arxiv.org/abs/2610.26035) — **Включена** (monthly-2026-10-01_2026-11-01 №58, 2026-10-19).
   Языковая модель выбора непосредственно участвует в рекомендательном ранжировании, хотя основной прирост даёт агентный пул кандидатов. Аффилиации: Università degli studi di Bari Aldo Moro; Otto-von-Guericke University; Leibniz Institute for Educational Media, Georg Eckert Institute.
83. [Learning Complementary Agent Groups via Task Hypergraphs for Next-POI Recommendation with Missing Modalities](https://arxiv.org/abs/2610.25801) — **Включена** (monthly-2026-10-01_2026-11-01 №59, 2026-10-19).
   Группы LLM-агентов подбираются для анализа кандидатов при отсутствующих текстах или изображениях и корректируют ранжирование мест. Аффилиации: Swinburne University of Technology; Australian Catholic University; University of Tennessee; University of Tokyo; Deakin University.
84. [DuoLM: Fast and Effective Personalized Recommendation with Language Models](https://arxiv.org/abs/2610.24481) — **Включена** (monthly-2026-10-01_2026-11-01 №60, 2026-10-17).
   Две языковые модели совместно обучаются персональному ранжированию; кэширование представлений и общий расчёт истории ускоряют сервинг. Аффилиации: независимый исследователь; University of California, Irvine; Google DeepMind; Oracle.
85. [QD-Rec: Open-Ended Evolution of Recommendations via Quality-Diversity](https://arxiv.org/abs/2610.23470) — **Не включена** (monthly-2026-10-01_2026-11-01 №61, 2026-10-16).
   Основной вклад — поиск разнообразных обоснований для поддержки решений: объекты выбирает бандит, а foundation-модель развивает гипотезы об их пригодности.
86. [FASHION-RQ: Mining Hierarchical Semantic Structure for Automated Evaluation of Fashion Retrieval](https://arxiv.org/abs/2610.17841) — **Не включена** (monthly-2026-10-01_2026-11-01 №62, 2026-10-13).
   Дискретная иерархия используется для создания тестовых запросов и разметки поиска одежды, а не для токенизации или индексации рекомендателя.
87. [Many Right Answers, One Training Example: Removing Responder Noise from GRPO for LLM Recommenders](https://arxiv.org/abs/2610.17771) — **Включена** (monthly-2026-10-01_2026-11-01 №63, 2026-10-13).
   Показывает, что в RL для LLM-рекомендаций объединение допустимых ответов по запросу уменьшает шум обучающего сигнала. Аффилиации: Nanyang Technological University.
88. [ARMED: Adaptive Retrieval-Augmented Medication Recommendation](https://arxiv.org/abs/2610.16440) — **Не включена** (monthly-2026-10-01_2026-11-01 №64, 2026-10-12).
   Узкий клинический RAG для выбора лекарств по медицинским данным; вклад относится к отбору клинических свидетельств, а не к каталожным рекомендациям.
89. [AlignPoison: Conditional Targeted Poisoning of Generative Recommenders via Decoding-Aligned Prefixes](https://arxiv.org/abs/2610.14487) — **Включена** (monthly-2026-10-01_2026-11-01 №65, 2026-10-10).
   Прямая оценка устойчивости генеративных рекомендателей к загрязнению обучающих взаимодействий; релевантна для защитного аудита. Аффилиации: University of North Carolina at Chapel Hill; University of Notre Dame; Meta.
90. [Beyond Sequences: Distilling Structured Decision Memory for LLM Recommendation](https://arxiv.org/abs/2610.11501) — **Включена** (monthly-2026-10-01_2026-11-01 №66, 2026-10-08).
   Структурированная память целей и компромиссов заменяет сырую историю при LLM-рекомендациях, в том числе при выборе между похожими объектами. Аффилиации: Alibaba Group.
91. [Multimodal Graph Retrieval-Augmented Sequential Recommendation via Collaborative Filtering Paths](https://arxiv.org/abs/2610.11228) — **Включена** (monthly-2026-10-01_2026-11-01 №67, 2026-10-08).
   Коллаборативные пути графа и мультимодальные признаки служат свидетельствами для оценки конкретных кандидатов мультимодальной LLM. Аффилиации: University of New South Wales.
92. [Training with Missed Targets in Generative Recommendation: Separating Supervision from Probability Competition](https://arxiv.org/abs/2610.10124) — **Включена** (monthly-2026-10-01_2026-11-01 №68, 2026-10-07).
   Контролируемый эксперимент разделяет пользу дополнительного надзора и вред конкуренции между обучающими целями и реальными кандидатами. Аффилиации: независимый исследователь; Zhejiang University.
93. [Personal-Agent Mediated Recommendation with Cross-Platform User History](https://arxiv.org/abs/2610.07588) — **Включена** (monthly-2026-10-01_2026-11-01 №69, 2026-10-06).
   Вводит бенчмарк и метод для агента, который использует разрешённую межплатформенную историю и не должен портить сильную исходную выдачу. Аффилиации: University of California San Diego; Meta AI.
94. [Learning Robust Personalized Prompts for LLM-Driven Sequential Recommendation](https://arxiv.org/abs/2610.03923) — **Включена** (monthly-2026-10-01_2026-11-01 №70, 2026-10-02).
   Персонализированные непрерывные промпты управляют генерацией следующего объекта, а ограничение дрейфа стабилизирует общую инструкцию. Аффилиации: Zhejiang University.
95. [When History Misleads: Asymmetric Margin Supervision for Instruction-Guided LLM Generative Recommendation](https://arxiv.org/abs/2610.02600) — **Включена** (monthly-2026-10-01_2026-11-01 №71, 2026-10-01).
   Обучение по отрыву от ближайшего конкурента помогает LLM учитывать текущий запрос, когда история пользователя указывает в другую сторону. Аффилиации: Duke University; Meta.
96. [AgentWebRec: Compact Evidence Fusion over the Agent Web for Personalized Recommendation](https://arxiv.org/abs/2610.01705) — **Включена** (monthly-2026-10-01_2026-11-01 №72, 2026-10-01).
   Изучает сбор и объединение ограниченного по бюджету объёма сведений от персональных агентов непосредственно для выбора рекомендаций. Аффилиации: MIIT Key Laboratory of Data and Decision Intelligence, Beihang University; The Hong Kong University of Science and Technology (Guangzhou).
97. [Do Recommenders Need to Think in Words? Latent Reasoning for Efficient LLM-Based Recommendation](https://arxiv.org/abs/2611.07866) — **Включена** (2026-W45 №1, 2026-11-05).
   LatentRec обучает промежуточные состояния по первому токену SID и удаляет вспомогательный модуль при развёртывании. Аффилиации: Tencent.
98. [The Popular Get More Popular: Auditing Brand Bias in Generative Search](https://arxiv.org/abs/2611.07614) — **Включена** (2026-W45 №2, 2026-11-05).
   Аудит товарных рекомендаций разделяет популярность бренда и знакомость модели с ним; контролируемая подмена названий проверяет влияние на позиции. Аффилиации: Politecnico di Milano.
99. [What Gets Hacked in a Collaborative Reward for LLM Recommenders: The Part That Does Not Depend on the User](https://arxiv.org/abs/2611.07588) — **Включена** (2026-W45 №3, 2026-11-05).
   Интервенции проверяют вклад среднего CF-скора товара в схлопывание экспозиции; центрирование и стандартизация повышают покрытие при сопоставимой точности. Аффилиации: University of California, San Diego; Google Inc.; University of Virginia; University of Melbourne; University of California, Davis.
100. [OptST: Optimizing Semantic Tokenization for LLM-Enhanced Recommendation](https://arxiv.org/abs/2611.07523) — **Включена** (2026-W45 №4, 2026-11-05).
   OptST адаптирует дискретизацию LLM-профилей под целевую рекомендацию и выбирает глубину токенов для конкретного взаимодействия. Аффилиации: Shenzhen Technology University; The Hong Kong Polytechnic University; McGill University; Shenzhen University.
101. [BRIDGE: Bridging the Semantic Quantization Gap for Generative Recommendation](https://arxiv.org/abs/2611.07425) — **Включена** (2026-W45 №5, 2026-11-05).
   BRIDGE возвращает SID-декодеру геометрию квантования через центроиды и дистилляцию соседства; есть ограниченный онлайн A/B-тест. Аффилиации: Kuaishou Technology.
102. [PMRecBench: A Benchmark for Personalization in Recommendation Agents under Multimodal Queries](https://arxiv.org/abs/2611.06349) — **Включена** (2026-W45 №6, 2026-11-04).
   PMRecBench отделяет соблюдение мультимодального запроса от персонализации по реальной истории и выявляет расхождение этих двух целей. Аффилиации: University College London; University of Amsterdam.
103. [Generative Retrieval under Real-Time Supply Constraints in Local Commerce](https://arxiv.org/abs/2611.06323) — **Включена** (2026-W45 №7, 2026-11-04).
   Индекс допустимых SID-префиксов на запрос связывает beam search с текущей доступностью продавцов; экономия вычислений при равном качестве не доказана. Аффилиации: Rajax Network Technology (Taobao Shangou of Alibaba).
104. [CARTBench: Rubric-Based Evaluation of Shopping Advice for Complex and Ambiguous Requests with Timelines](https://arxiv.org/abs/2611.05862) — **Включена** (2026-W45 №8, 2026-11-04).
   CARTBench оценивает рекомендации товаров при меняющихся требованиях по экспертным критериям, разделяя базовое выполнение и качество совета. Аффилиации: Tsinghua University; Xiaohongshu Inc.; Shanghai Jiao Tong University; Zhejiang University.
105. [Item Representations Matter: Bridging Hard Semantic IDs and Soft Prototype Mixtures for Generative Retrieval](https://arxiv.org/abs/2611.05799) — **Включена** (2026-W45 №9, 2026-11-04).
   CAP-Mix сопоставляет мягкие прототипы с жёсткими SID и плоскими эмбеддингами в генеративном поиске следующего объекта. Аффилиации: Meta; Texas A&M University.
106. [HARP: Training-Free Dual-Profile Agentic Communication for LLM-Based Recommendation](https://arxiv.org/abs/2611.05319) — **Включена** (2026-W45 №10, 2026-11-03).
   HARP переносит сопоставление парных профилей пользователя и объекта на этап retrieval и обновляет память без дообучения LLM. Аффилиации: Harbin Institute of Technology, Shenzhen; Great Bay University; Shenzhen Loop Area Institute.
107. [OneTrans-GSR: A Generative Slate Ranking Paradigm Unifying Reranking and Mix-Ranking with One Autoregressive Transformer](https://arxiv.org/abs/2611.04720) — **Включена** (2026-W45 №11, 2026-11-03).
   OneTrans-GSR генерирует единый список из разных типов контента с ограничениями при декодировании; онлайн проверены бизнес-метрики и задержка. Аффилиации: ByteDance.
108. [ZeroGR: Filtering-First Constrained Decoding for Generative Recommendation](https://arxiv.org/abs/2611.04715) — **Включена** (2026-W45 №12, 2026-11-03).
   ZeroGR отсекает невалидные префиксы до оценки и оптимизирует GPU-индекс и его обновление для SID-декодирования. Аффилиации: The University of Hong Kong; Peking University; Kuaishou Technology; Huazhong University of Science and Technology.
109. [$τ$-Rec-Books: A Disclosure-Controlled Benchmark for Requirement Elicitation in Agentic Recommender Systems](https://arxiv.org/abs/2611.04459) — **Включена** (2026-W45 №13, 2026-11-03).
   Контролируемое раскрытие требований в книжном бенчмарке показывает, где агенты не задают вопросы или не используют отказы; оценка не требует LLM-судьи. Аффилиации: Independent Researcher, Mountain View, CA, USA; Princeton University.
110. [ReuseGR: Offline--Online Decoupled Generative Retrieval via Adaptive Prefix Reuse](https://arxiv.org/abs/2611.04259) — **Включена** (2026-W45 №14, 2026-11-03).
   Хотя применение связано с поисковой рекламой, ядро ReuseGR — генерация общих SID-префиксов офлайн и персонализированных окончаний онлайн с A/B-проверкой. Аффилиации: Xidian University; Alibaba International Digital Commerce Group.
111. [IntentGEO: Intent-aware Generative Engine Optimization for Recommendation](https://arxiv.org/abs/2611.04225) — **Не включена** (2026-W45 №15, 2026-11-03).
   IntentGEO оптимизирует переписывание описаний ради видимости и позиций цитирования; это продвижение товара, а не улучшение рекомендателя или аудит его качества.
112. [IDs That Mean Something: A Hands-On Tutorial on Semantic IDs for Recommender Systems](https://arxiv.org/abs/2611.04140) — **Включена** (2026-W45 №16, 2026-11-03).
   Практический учебный материал напрямую посвящён построению, оценке и применению семантических идентификаторов в системах рекомендаций. Аффилиации: Huawei Ireland Research Center; University College Dublin.
113. [Diverse-Teacher On-Policy Distillation for Generative Recommendation](https://arxiv.org/abs/2611.03272) — **Включена** (2026-W45 №17, 2026-11-02).
   HERO покрывает редкие SID-пути при дистилляции от учителей, специализирующихся по популярности; метод проверен онлайн на 1688. Аффилиации: University of Science and Technology of China; National University of Singapore; Alibaba Group.
114. [Preprocessing Choices in Fine-Tuning Data Matter: Utility and Demographic Sensitivity in LLM-Based Recommendation](https://arxiv.org/abs/2611.03113) — **Включена** (2026-W45 №18, 2026-11-02).
   Контролируемое дообучение LLM-рекомендателя разделяет влияние предобработки на корректность выдачи, полезность и различия между демографическими группами. Аффилиации: Istanbul Technical University.
115. [PACERec: Progressive Adaptation of LLM Item Embeddings with Collaborative Evidence for Recommendation](https://arxiv.org/abs/2611.03068) — **Не включена** (2026-W45 №19, 2026-11-02).
   Flow matching адаптирует статические LLM-эмбеддинги для обычного последовательного скоринга; сам метод не генерирует объекты и не формирует семантических токенов или индекса.
116. [Utility-Aware Generative Recommendation: Utility-Enriched Semantic Codes and Utility-Guided Decoding](https://arxiv.org/abs/2611.02981) — **Включена** (2026-W45 №20, 2026-11-02).
   UAGR кодирует полезность в SID и использует прогнозы постпоказных действий прямо в beam search; есть внедрение на Kuaishou. Аффилиации: Kuaishou Technology.
117. [Think Globally, Generate Personally: Multi-View Thinking with Adaptive Generation for Generative Recommendation](https://arxiv.org/abs/2611.02463) — **Включена** (2026-W45 №21, 2026-11-02).
   MV-Thinker согласует недавнюю и полную историю и адаптирует преобразования декодера для последовательных решений по SID. Аффилиации: City University of Hong Kong; Tencent.
118. [Multi-Teacher Reasoning Distillation for LLM Recommendation with Self-Exploration](https://arxiv.org/abs/2611.02457) — **Включена** (2026-W45 №22, 2026-11-02).
   MUSE оценивает рассуждения нескольких LLM-учителей и студента по улучшению ранга целевого объекта во всём каталоге, а не по сходству с ответом учителя. Аффилиации: The Hong Kong Polytechnic University; Nanyang Technological University.
119. [RecGroupMemory: Feedback-Aware Cohort Memory for E-Commerce Recommendation](https://arxiv.org/abs/2611.02453) — **Включена** (2026-W45 №23, 2026-11-02).
   Групповая память напрямую управляет планированием рекомендаций LLM; онлайн-сравнение ограничено выбранной когортой Taobao. Аффилиации: аффилиации авторов не указаны.
120. [TS-GEAR: Taobao Shangou GEnerative Ad Retrieval](https://arxiv.org/abs/2611.12180) — **Включена** (2026-W46 №1, 2026-11-09).
   Несмотря на рекламный сценарий, основной вклад — генеративный отбор кандидатов с географическими префиксами SID для учёта зоны доставки. Аффилиации: Alibaba Group.
121. [RecoGEM: A Serving System for Production-Scale Generative Recommendation](https://arxiv.org/abs/2611.12296) — **Включена** (2026-W46 №2, 2026-11-09).
   Промышленная система сервинга специально для авторегрессионной генерации идентификаторов; приведены пропускная способность и P99. Аффилиации: The University of Hong Kong; Kuaishou Technology; Peking University; Renmin University of China.
122. [ReSID: Rethinking Long-Tail Retrieval in Generative Recommendation through Item Reachability](https://arxiv.org/abs/2611.16404) — **Включена** (2026-W46 №3, 2026-11-12).
   Анализирует потери длинного хвоста на этапах построения SID, декодирования и сопоставления; есть код и промышленная проверка. Аффилиации: Alibaba International Digital Commerce Group; Nankai University.
123. [TriGen: A Generative Paradigm for Trigger-Induced Recommendation](https://arxiv.org/abs/2611.16395) — **Включена** (2026-W46 №4, 2026-11-12).
   Генерация SID привязана к только что выбранному объекту и учитывает долгосрочные предпочтения; есть A/B-тесты на шести рынках. Аффилиации: Alibaba International Digital Commerce Group; Nankai University; Independent Researcher.
124. [From Tokens to Behaviors: Rethinking Generative Recommendation for User Trajectory Prediction](https://arxiv.org/abs/2611.16159) — **Включена** (2026-W46 №5, 2026-11-12).
   Генеративная модель прогнозирует несколько будущих взаимодействий, декодируя токены SID объекта параллельно на каждом шаге траектории. Аффилиации: Tongji University; The Chinese University of Hong Kong; Kuaishou Technology; Fudan University.
125. [SimRec: Learning to Search, Ask, and Recommend from Simulated Interaction](https://arxiv.org/abs/2611.15426) — **Включена** (2026-W46 №6, 2026-11-11).
   Обучает полную политику рекомендательного агента: поиск в каталоге, уточнение пожеланий и пересмотр отклонённых рекомендаций. Аффилиации: Zhejiang University; Tsinghua University; Hikvision Research Institute.
126. [SHARP: Semantic Hierarchical Agentic Reasoning for Next POI Prediction with Dynamic Memory](https://arxiv.org/abs/2611.14220) — **Включена** (2026-W46 №7, 2026-11-10).
   Объединяет LLM-прогноз категорий мест с обучаемыми SID и динамической памятью для рекомендации конкретных POI. Аффилиации: University of Electronic Science and Technology of China.
127. [KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation](https://arxiv.org/abs/2611.16795) — **Включена** (2026-W46 №8, 2026-11-12).
   Бенчмарк прямо проверяет генеративные методы в меняющемся каталоге по точности, разнообразию и нескольким целям. Аффилиации: University of Science and Technology of China; Kuaishou Technology.
128. [Benchmarking LLM Next-Step Recommendations with Knowledge Space Theory](https://arxiv.org/abs/2611.13667) — **Не включена** (2026-W46 №9, 2026-11-10).
   Тест проверяет вывод допустимого учебного шага из формальных пререквизитов, а не качество персональных рекомендаций или их пользу для учащегося.
129. [Your Algorithm: Giving People More Ways to Personalize Facebook Recommendations](https://engineering.fb.com/2026/11/10/ml-applications/your-algorithm-giving-people-more-ways-to-personalize-facebook-recommendations/) — **Включена** (2026-W46 №10, 2026-11-10).
   Инженерная статья описывает, как LLM обновляют предпочтения и фильтруют реальную выдачу Feed и Reels; это не просто анонс функции. Аффилиации: аффилиации авторов на странице не указаны (источник: Engineering at Meta).
130. [Speculative Decoding for Semantic-ID-Based Generative Recommendations](https://arxiv.org/abs/2611.32855) — **Включена** (2026-W48 №1, 2026-11-24).
   Декодер для SID подтверждает точный top-K либо сообщает границу приближения при исчерпании бюджета. Аффилиации: Etsy Inc..
131. [Multi-Modal Causal Disentanglement for Multi-Domain Sequential Audio Recommendation](https://arxiv.org/abs/2611.33628) — **Включена** (2026-W48 №2, 2026-11-25).
   Мультимодальные SID из текста, изображений и аудио связывают домены рекомендаций; подход проверен онлайн для песен, плейлистов и подкастов. Аффилиации: Hangzhou Dianzi University; NetEase Cloud Music.
132. [Agentic Waterfall: An Intent-Driven Information Discovery Framework for Reclaiming User Control in the Attention Economy](https://arxiv.org/abs/2611.34407) — **Включена** (2026-W48 №3, 2026-11-25).
   LLM управляет персональной лентой с учётом явных запросов и просмотров; новый протокол проверяет соблюдение меняющихся целей. Аффилиации: 2012 Laboratories, Huawei.
133. [Towards Realistic Evaluation of Uncertainty Quantification for LLM-Based Recommender Systems](https://arxiv.org/abs/2611.33036) — **Включена** (2026-W48 №4, 2026-11-24).
   Прямо сравнивает сигналы неопределённости для готовых рейтингов LLM, отделяя обнаружение ошибок от изменения самой выдачи. Аффилиации: University of Wisconsin–Madison; Northwestern University; University of California, Los Angeles; The University of North Carolina at Chapel Hill.
134. [Needwise: Generation-Free Conversational Recommendation from Need-Level Typed Decisions](https://arxiv.org/abs/2611.31175) — **Включена** (2026-W48 №5, 2026-11-23).
   Языковая модель ранжирует варианты по явным требованиям через вероятности фиксированных ответов; проверены качество, задержка и отзыв требований. Аффилиации: Adobe Research; Adobe Inc..
135. [Grounding User Preferences in Shared Multimodal Concepts for Recommendation](https://arxiv.org/abs/2611.34436) — **Включена** (2026-W48 №6, 2026-11-25).
   Канонические понятия, извлечённые мультимодальной LLM, становятся общими единицами представления объектов и пользовательских предпочтений. Аффилиации: School of Data Science, Fudan University.
136. [From Head to Tail: LLM-Augmented Sequential Recommendation and Trade-off Optimization](https://arxiv.org/abs/2611.31052) — **Не включена** (2026-W48 №7, 2026-11-23).
   LLM лишь генерирует дополнительные взаимодействия для обучения обычного SASRec; вклад в аугментацию длинного хвоста, а не в LLM-рекомендатель.
137. [Learning the Platform, Not the Learner: Sequencing Shortcuts in the Offline Evaluation of Educational Recommender Systems and LLM Rankers](https://arxiv.org/abs/2611.33240) — **Включена** (2026-W48 №8, 2026-11-24).
   Прямой аудит LLM-ранжировщиков показывает, как структура курса и случайные негативные примеры завышают офлайн-оценку персонализации. Аффилиации: École Nationale Supérieure d’Art et de Design (ENSAD); Hassan II University of Casablanca.
138. [C3H: Compression-to-Consensus Criteria Hijacking in Multimodal LLM Recommender Systems](https://arxiv.org/abs/2611.32780) — **Включена** (2026-W48 №9, 2026-11-24).
   Прямой аудит устойчивости мультимодальных LLM-рекомендателей показывает, что агрегированные метрики могут скрывать изменения видимости отдельных объектов. Аффилиации: College of Computing and Data Science, Nanyang Technological University.
139. [SARA: An Auditor-in-the-Loop LLM Recommender for Sustainability Reports](https://arxiv.org/abs/2611.30839) — **Не включена** (2026-W48 №10, 2026-11-23).
   Отраслевой поиск фрагментов отчётов по нормативным требованиям, а не персональный рекомендатель или метод генерации идентификаторов объектов.
