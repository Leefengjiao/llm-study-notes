import { defineConfig } from 'vitepress'

export default defineConfig({
  title: "🧠 LLM 学习笔记",
  description: "大模型学习路线图 | 面试问答 | LangChain 实战",
  lang: "zh-CN",
  base: "/llm-study-notes/",
  
  lastUpdated: true,

  head: [
    ['link', { rel: 'icon', href: '/llm-study-notes/favicon.ico' }],
    ['meta', { name: 'theme-color', content: '#5b65f5' }],
  ],

  themeConfig: {
    logo: null,
    siteTitle: "🧠 LLM 学习笔记",

    nav: [
      { text: "📖 学习路线", link: "/README" },
      { text: "📝 面试问答", link: "/interview/README" },
      { text: "🦜 LangChain 课程", link: "/courses/langchain-course/README" },
      { text: "💻 代码示例", link: "/code/README" },
      { text: "🏆 GitHub 资源", link: "/github-llm-resources" },
    ],

    sidebar: [
      {
        text: "🚀 快速开始",
        collapsed: false,
        items: [
          { text: "🏠 首页", link: "/" },
          { text: "📖 学习路线图", link: "/README" },
          { text: "📊 学习进度", link: "/progress" },
        ],
      },
      {
        text: "📗 Phase 1: 基础理论",
        collapsed: true,
        items: [
          { text: "01. 神经网络与深度学习基础", link: "/topics/01-deep-learning-basics" },
          { text: "02. NLP 基础概念", link: "/topics/02-nlp-basics" },
          { text: "03. 语言模型基础", link: "/topics/03-language-model-basics" },
        ],
      },
      {
        text: "📘 Phase 2: 核心技术",
        collapsed: true,
        items: [
          { text: "04. Transformer 架构", link: "/topics/04-transformer-architecture" },
          { text: "05. Pre-training 详解", link: "/topics/05-pretraining" },
          { text: "06. Decoder-only 架构", link: "/topics/06-decoder-only" },
        ],
      },
      {
        text: "📙 Phase 3: 对齐与微调",
        collapsed: true,
        items: [
          { text: "07. 监督微调 (SFT)", link: "/topics/07-sft" },
          { text: "08. RLHF 与 DPO", link: "/topics/08-rlhf-dpo" },
          { text: "09. Prompt Engineering", link: "/topics/09-prompt-engineering" },
        ],
      },
      {
        text: "📕 Phase 4: 工程实践",
        collapsed: true,
        items: [
          { text: "10. 推理优化", link: "/topics/10-inference-optimization" },
          { text: "11. RAG", link: "/topics/11-rag" },
          { text: "12. 评估与基准", link: "/topics/12-evaluation" },
        ],
      },
      {
        text: "📓 Phase 5: 进阶专题",
        collapsed: true,
        items: [
          { text: "13. 多模态大模型", link: "/topics/13-multimodal" },
          { text: "14. LLM Agent", link: "/topics/14-agents" },
          { text: "15. 安全与对齐", link: "/topics/15-safety-alignment" },
        ],
      },
      {
        text: "📝 面试问答",
        collapsed: true,
        items: [
          { text: "索引", link: "/interview/README" },
          { text: "基础篇", link: "/interview/01-basics" },
          { text: "Transformer 篇", link: "/interview/02-transformer" },
          { text: "训练与微调篇", link: "/interview/03-training" },
          { text: "工程实践篇", link: "/interview/04-engineering" },
          { text: "进阶与开放篇", link: "/interview/05-advanced" },
        ],
      },
      {
        text: "🦜 LangChain 课程",
        collapsed: true,
        items: [
          { text: "课程总览", link: "/courses/langchain-course/README" },
          { text: "01. AI通识与基础", link: "/courses/langchain-course/notes/01-ai-fundamentals" },
          { text: "02. LangChain入门", link: "/courses/langchain-course/notes/02-langchain-intro" },
          { text: "03. Agent进阶", link: "/courses/langchain-course/notes/03-agent-advanced" },
          { text: "04. Agentic RAG", link: "/courses/langchain-course/notes/04-agentic-rag" },
          { text: "05. LangGraph", link: "/courses/langchain-course/notes/05-langgraph" },
          { text: "06. 项目实战", link: "/courses/langchain-course/notes/06-project" },
          { text: "07. LangSmith", link: "/courses/langchain-course/notes/07-langsmith" },
          { text: "🎯 面试题", link: "/courses/langchain-course/notes/interview-questions" },
        ],
      },
      {
        text: "🔗 资源与代码",
        collapsed: true,
        items: [
          { text: "GitHub 资源汇总", link: "/github-llm-resources" },
          { text: "代码示例", link: "/code/README" },
        ],
      },
    ],

    socialLinks: [
      { icon: "github", link: "https://github.com/Leefengjiao/llm-study-notes" },
    ],

    footer: {
      message: "持续学习中 — 每次 commit 都是一次进步 💪",
      copyright: "Copyright © 2026",
    },

    editLink: {
      pattern: "https://github.com/Leefengjiao/llm-study-notes/edit/main/:path",
      text: "在 GitHub 上编辑此页",
    },

    search: {
      provider: "local",
      options: {
        locales: {
          zh: {
            translations: {
              button: { buttonText: "搜索文档", buttonAriaLabel: "搜索" },
              modal: { noResultsText: "未找到结果" },
            },
          },
        },
      },
    },

    docFooter: {
      prev: "上一篇",
      next: "下一篇",
    },

    lastUpdatedText: "最后更新",
  },

  ignoreDeadLinks: true,

  markdown: {
    lineNumbers: true,
  },
})
