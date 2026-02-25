import { MilvusClient, DataType } from "@zilliz/milvus2-sdk-node";
import { OpenAIEmbeddings } from "@langchain/openai";
import { EPubLoader } from "@langchain/community/document_loaders/fs/epub";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { fileURLToPath } from "node:url";
import { dirname } from "node:path";
import { join } from "path";
import fs from "fs";
import 'dotenv/config'

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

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

const res = await client.hasCollection({
  collection_name: COLLECTION_NAME,
});

console.log("collection is existed:", res.value);

if (!res.value) {
  console.log("create collection start");
  await client.createCollection({
    collection_name: COLLECTION_NAME,
    fields: [
      {
        name: "id",
        is_primary_key: true,
        data_type: DataType.Int64,
        autoID: true,
      },
      {
        name: "book_name",
        data_type: DataType.VarChar,
        max_length: 256,
      },
      {
        name: "chapter_num",
        data_type: DataType.Int64,
      },
      {
        name: "content",
        data_type: DataType.VarChar,
        max_length: 10240,
      },
      {
        name: "vector",
        data_type: DataType.FloatVector,
        dim: DIM,
      },
    ],
    index_params: [
      {
        index_type: "AUTOINDEX",
        metric_type: "COSINE",
        field_name: "vector",
      },
    ],
  });
  console.log("create collection success");
}

const files = fs.readdirSync(join(__dirname, "../assets"));

console.log("读取assets目录下的文件，获取文件数量:", files.length);

const embeddings = new OpenAIEmbeddings({
  openAIApiKey: process.env.EMBEDDINGS_API_KEY,
  modelName: "text-embedding-v4",
  configuration: {
    baseURL: process.env.EMBEDDINGS_BASE_URL,
  },
  dimensions: DIM,
});

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 50,
});

for (const file of files) {
  const embeddingPromises = [];
  const entities = [];

  const res = await client.query({
    collection_name: COLLECTION_NAME,
    filter: `book_name == '${file.split(".")[0]}'`,
    output_fields: ["book_name"],
    limit: 1,
  });

  if (res.data.length > 0) {
    console.log(`电子书${file}，已载入，skip`);
    continue;
  }

  /**
   * @type {DocumentLoader}
   */
  let loader;

  if (file.endsWith(".epub")) {
    loader = new EPubLoader(join(__dirname, `../assets/${file}`), {
      splitChapters: true,
    });
  } else if (file.endsWith(".pdf")) {
    loader = new PDFLoader(join(__dirname, `../assets/${file}`));
  }

  const docs = await loader.load();

  console.log("加载电子书:", file, "，获取章节数量:", docs.length);

  for (let i = 0; i < docs.length; i++) {
    const doc = docs[i];

    if (doc.pageContent.length === 0) {
      continue;
    }
    // 拆分文档内容

    const texts = await splitter.splitText(doc.pageContent);

    console.log(
      `章节 ${i} 章节总长度${doc.pageContent.length}，获取段落数量:${texts.length}`,
    );

    for (let j = 0; j < texts.length; j++) {
      const text = texts[j];
      embeddingPromises.push(
        embeddings.embedQuery(text).then((embedding) => {
          console.log(
            `电子书${file.replace(".epub", "")}，章节${i}，段落${j}，embedding完成`,
          );
          entities.push({
            book_name: file.replace(".epub", ""),
            chapter_num: i,
            content: text,
            vector: embedding,
          });
        }),
      );
    }
  }

  if (entities.length === 0) {
    console.log(`电子书${file}，章节内容为空，skip`);
    continue;
  }

  console.log(`开始embedding，数量共计：${embeddingPromises.length}`);
  await Promise.all(embeddingPromises);
  console.log("embedding完成");

  // backup
  fs.writeFileSync(
    join(__dirname, `../entities/entities-${file.split(".")[0]}.json`),
    JSON.stringify(entities),
    {
      encoding: "utf-8",
    },
  );

  const insertRes = await client.insert({
    collection_name: COLLECTION_NAME,
    fields_data: entities,
  });

  console.log(
    `电子书 ${file} insert完成 error_count=${insertRes.err_index.length} success_count=${insertRes.success_count}`,
  );
}
