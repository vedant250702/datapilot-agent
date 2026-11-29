import psycopg2

conn = psycopg2.connect(
    host="localhost",
    port=5433,
    database="data_agent",
    user="postgres",
    password="12345678"
)

print("Connected to PostgreSQL successfully!")

cursor = conn.cursor()

cursor.execute("select table_name from information_schema.tables where table_schema='public'")
tables = cursor.fetchall()

# userSchemas="Tables:"

# for table in tables:
#     userSchemas+=f"\n Table Name: {table[0]}"
#     cursor.execute("select column_name,data_type from information_schema.columns where table_name=%s",(table))
#     columns=cursor.fetchall()
#     userSchemas+="\n Schemas:"

#     for column,data_type in columns:
#         userSchemas+=f"\n \t {column} : {data_type}"
#     cursor.execute(f"select * from {table[0]} limit 3")
#     sample_data=cursor.fetchall()
#     userSchemas+=f"\n Sample Data: \n"
#     for row in sample_data:
#         userSchemas+=f"\t{str(row)}\n"
#     userSchemas+="\n"
# print(userSchemas)


schema_context="Tables:"
schema_name="public"

cursor.execute("select table_name from information_schema.tables where table_schema=%s",(schema_name,))
tables = cursor.fetchall()

            # Creating the Structured Schema of my tables to let LLM understand it properly
for table in tables:
    schema_context+=f"\n Table Name: {table[0]}"
    cursor.execute("select column_name,data_type from information_schema.columns where table_name=%s",(table[0],))
    columns=cursor.fetchall()
    schema_context+="\n Schemas:"

    for column,data_type in columns:
        schema_context+=f"\n \t {column} : {data_type}"
                

        # Sample data to let LLM understand 
        cursor.execute(f"select * from {table[0]} limit 3")
        sample_data=cursor.fetchall()
        schema_context+=f"\n Sample Data: \n"
        for row in sample_data:
            schema_context+=f"\t{str(row)}\n"

print(schema_context)


cursor.close()
conn.close()