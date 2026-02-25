import { MilvusClient, DataType } from "@zilliz/milvus2-sdk-node";
import { join } from "path";
import { fileURLToPath } from "url";
import { dirname } from "path";
import fs from "fs";

const COLLECTION_NAME = "books";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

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

const status = await client.describeCollection({
  collection_name: COLLECTION_NAME,
});

console.log("status:", status.schema.fields);

const resAlter = await client.alterCollectionProperties({
  collection_name: COLLECTION_NAME,
  fields: [
    {
      name: "id",
      is_primary_key: true,
      data_type: DataType.Int64,
      autoID: true,
    },
  ],
});

console.log("resAlter:", resAlter);

const status2 = await client.describeCollection({
  collection_name: COLLECTION_NAME,
});

console.log("status2:", status2.schema.fields);

const entities = JSON.parse(
  fs.readFileSync(join(__dirname, "../entities.json"), {
    encoding: "utf-8",
  }),
);

const insertRes = await client.insert({
  collection_name: COLLECTION_NAME,
  fields_data: entities,
});

console.log("insertRes:", insertRes);

console.log(
  `insert完成 error_count=${insertRes.err_index.length} success_count=${insertRes.succ_index.length}`,
);
