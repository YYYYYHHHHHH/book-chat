import { MilvusClient, DataType } from "@zilliz/milvus2-sdk-node";
import { OpenAIEmbeddings, ChatOpenAI } from "@langchain/openai";
import 'dotenv/config'

const COLLECTION_NAME = "books";
const DIM = 1024;

const client = new MilvusClient({
  address:
    process.env.MILVUS_URI,
  token:
    process.env.MILVUS_TOKEN,
});

console.log("connect start");

await client.connect();

console.log("connect success");

await client.loadCollection({
  collection_name: COLLECTION_NAME,
});

console.log("loadCollection success");

const question = "巴菲特致股东给股东们都说了啥，他的核心观点都有哪些";

const embeddings = new OpenAIEmbeddings({
  openAIApiKey: process.env.EMBEDDINGS_API_KEY,
  modelName: "text-embedding-v4",
  configuration: {
    baseURL: process.env.EMBEDDINGS_BASE_URL,
  },
  dimensions: DIM,
});

const questionEmbedding = await embeddings.embedQuery(question);

const res = await client.search({
  collection_name: COLLECTION_NAME,
  data: questionEmbedding,
  limit: 20,
  output_fields: ["content"],
});

const llm = new ChatOpenAI({
  openAIApiKey: process.env.OPENAI_API_KEY,
  modelName: "qwen-plus",
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
});

const prompt = `
你是一个拥有丰富经验的财经投资专家，你会根据用户的投资观点去做总结回答，并且会围绕着观点去做实际例子的解说

用户的观点是：${res.results.map((item, index) => `${index + 1}. ${item.content}`).join("\n")}

你将会：
1. 总结用户的观点
2. 围绕着用户观点去做实际例子的解说
3. 提出与用户观点想反的观点
4. 提出反驳的例子
5. 做一个最终总结
`;


const result = await llm.invoke(prompt);

console.log(result.content);
