- 我的服务器有8*A100 80G可用,huggingface的access token已在环境变量HF_TOKEN。
- 以下是几个重要网址（1是medgemma模型，2是kaggle竞赛），在你不确定最佳实践与要求的时候，上网查找（任何时候详细调研都是很重要的）：
1.https://huggingface.co/google/medgemma-1.5-4b-it 
2.https://www.kaggle.com/competitions/med-gemma-impact-challenge

2.我的目标是把gemmalung这个项目做成一个kaggel上med-gemma-impact-challenge的一个方案，力争拿到好成绩，这个竞赛需要用到google/medgemma-1.5-4b-it这个模型

- 这一整个项目都在dcld 这个conda 环境下运行，这个环境可能会出现问题，你需要随时修复
- 默认使用GPU 7运行vllm，长时间部署medgemma模型
MedGemma 模型已成功部署在 GPU 7 上：
| 项目 | 状态 |
|------|------|
| 模型 | google/medgemma-1.5-4b-it |
| GPU | GPU 7 (A100 80GB) |
| 显存占用 | ~74GB |
| API 地址 | http://127.0.0.1:8000 |
| tmux 会话 | omo-vllm-medgemma |
| 日志文件 | /staff/jiaqiwei/DCLD/vllm-medgemma-service/logs/latest.log |
- 下面给出kaggle竞赛的要求：
Overview
In this competition, you’ll use MedGemma and other open models from Google’s Health AI Developer Foundations (HAI-DEF) to build human-centered AI applications.

Start

a month ago
Close
15 days to go
Description
AI is already reshaping medicine, from diagnostics to drug discovery. But many clinical environments can’t rely on large, closed models that require constant internet access or centralized infrastructure. They need adaptable, privacy-focused tools that can run anywhere care is delivered.

To meet this need, Google has released open-weight models specifically designed to help developers more efficiently create novel healthcare and life sciences applications. MedGemma and the rest of HAI-DEF collection give developers a starting point for building powerful tools while allowing them full control over the models and associated infrastructure.

In this competition, you’ll use these models to build full fledged demonstration applications. Whether you’re building apps to streamline workflows, support patient communication, or facilitate diagnostics, your solution should demonstrate how these tools can enhance healthcare.

Evaluation
Minimum requirements
To be considered a valid contribution, your submission should include:

a high-quality writeup describing use of a specific HAI-DEF model,
associated reproducible code for your initial results, and
a video for judging.
Your complete submission consists of a single package containing your video (3 minutes or less) and write-up (3 pages or less). This single entry can be submitted to the main competition track, and one special technology award, so separate submissions are not required. Read the section Submission Instructions for more details. Please follow the provided write-up template and refer to the judging criteria for all content requirements.

Evaluation Criteria
Submissions are evaluated on the following criteria:

Criteria (percentage)	Description
Effective use of HAI-DEF models
(20%)	Are HAI-DEF models used appropriately?

You will be assessed on: whether the submission proposes an application that uses HAI-DEF models to their fullest potential, where other solutions would likely be less effective.

Note: Use of at least one of HAI-DEF models such as MedGemma is mandatory.
Problem domain
(15%)	How important is this problem to solve and how plausible is it that AI is the right solution?

You will be assessed on: storytelling, clarity of problem definition, clarity on whether there is an unmet need, the magnitude of the problem, who the user is and their improved journey given your solution.
Impact potential
(15%)	If the solution works, what impact would it have?

You will be assessed on: clear articulation of real or anticipated impact of your application within the given problem domain and description of how you calculated your estimates.
Product feasibility
(20%)	Is the technical solution clearly feasible?

You will be assessed on: technical documentation detailing model fine-tuning, model's performance analysis, your user-facing application stack, deployment challenges and how you plan on overcoming them. Consideration of how a product might be used in practice, rather than only for benchmarking.
Execution and communication (30%)	What is the quality of your project's execution and your clear and concise communication of your work? Your main submission package follows the provided template and includes a mandatory video demo and a write-up with links to your source material.

You will be assessed on: the clarity, polish, and effectiveness of your video demonstration; the completeness and readability of your technical write-up; and the quality of your source code (e.g., organization, comments, reusability). Judges will look for a cohesive and compelling narrative across all submitted materials that effectively articulates how you meet the rest of the judging criteria.
Timeline
January 13, 2026 - Start Date.
February 24, 2026 - Final Submission Deadline.
March 17 - 24, 2026 - Anticipated Results Announcement - Time required to evaluate results is dependent on the number of submissions.
All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted. The competition organizers reserve the right to update the contest timeline if they deem it necessary.