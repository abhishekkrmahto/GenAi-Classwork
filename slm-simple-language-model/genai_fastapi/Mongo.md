-----------------------------------------MONGO-DB------------------------------------
db = client["mydb"]
col = db["users"]

await col.insert_one({"name": "Ravi", "age": 25})
await col.insert_many([{"name": "A"}, {"name": "B"}])


1. Create (insert)
python
await col.insert_one({"name": "Ravi", "age": 25})
await col.insert_many([{"name": "A"}, {"name": "B"}])
2. Read (find)
python
await col.find_one({"name": "Ravi"})
cursor = col.find({"age": {"$gt": 20}})
docs = await cursor.to_list(length=100)

await col.count_documents({"age": {"$gt": 20}})
await col.estimated_document_count()      # fast, no filter
await col.distinct("name")

Cursor methods (chain on find()):

python
col.find().sort("age", -1).skip(10).limit(5)
col.find({}, {"name": 1, "_id": 0})       # projection
3. Update
python
await col.update_one({"name": "Ravi"}, {"$set": {"age": 26}})
await col.update_many({"age": {"$lt": 18}}, {"$set": {"minor": True}})
await col.replace_one({"name": "Ravi"}, {"name": "Ravi", "age": 30})
await col.update_one({"name": "X"}, {"$set": {"age": 1}}, upsert=True)  # insert if missing

Atomic find-and-modify (returns the document):

python
await col.find_one_and_update({"name": "Ravi"}, {"$inc": {"age": 1}}, return_document=True)
await col.find_one_and_replace(filter, new_doc)
await col.find_one_and_delete(filter)
4. Delete
python
await col.delete_one({"name": "Ravi"})
await col.delete_many({"age": {"$lt": 18}})
await col.drop()                           # delete whole collection
5. Bulk operations
python
from pymongo import InsertOne, UpdateOne, DeleteOne

await col.bulk_write([
    InsertOne({"name": "C"}),
    UpdateOne({"name": "A"}, {"$set": {"age": 5}}),
    DeleteOne({"name": "B"}),
])
6. Aggregation
python
pipeline = [
    {"$match": {"age": {"$gte": 18}}},
    {"$group": {"_id": "$city", "total": {"$sum": 1}, "avg_age": {"$avg": "$age"}}},
    {"$sort": {"total": -1}},
]
result = await col.aggregate(pipeline).to_list(None)

Common stages: $match, $group, $project, $sort, $limit, $skip, $lookup (join), $unwind, $addFields, $count, $facet, $out, $merge.

7. Indexes
python
await col.create_index("email", unique=True)
await col.create_index([("name", 1), ("age", -1)])   # compound
await col.create_index("created_at", expireAfterSeconds=3600)  # TTL
await col.list_indexes().to_list(None)
await col.drop_index("email_1")
8. Database and collection management
python
await client.list_database_names()
await db.list_collection_names()
await db.create_collection("logs")
await db.drop_collection("logs")
await client.drop_database("mydb")
await col.rename("new_name")
await db.command("ping")
9. Transactions (needs a replica set or Atlas)
python
async with await client.start_session() as session:
    async with session.start_transaction():
        await col.insert_one({"a": 1}, session=session)
        await col.update_one({"a": 1}, {"$set": {"b": 2}}, session=session)
10. Query operators
Type	Operators
Comparison	$eq $ne $gt $gte $lt $lte $in $nin
Logical	$and $or $not $nor
Element	$exists $type
Array	$all $elemMatch $size
Evaluation	$regex $expr $text
11. Update operators
Type	Operators
Fields	$set $unset $inc $mul $min $max $rename $currentDate
Arrays	$push $pull $addToSet $pop $each

Example: {"$push": {"tags": "new"}}, {"$inc": {"views": 1}}