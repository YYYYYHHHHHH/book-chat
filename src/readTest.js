import { MilvusClient, DataType } from "@zilliz/milvus2-sdk-node";

const COLLECTION_NAME = "books";

const client = new MilvusClient({
  address:
    process.env.MILVUS_URI,
  token:
    process.env.MILVUS_TOKEN,
});

console.log("connect start");

await client.connect();

console.log("connect success");


const res = await client.query({
  collection_name: COLLECTION_NAME,
  filter: "book_name == '巴菲特致股东的信 (原书第4版)：投资者和公司高管教程'",
  output_fields: ["content"],
});

console.log("query success:", res.data);