import psycopg2
from typing import Literal

class DatabaseUtils:
    def __init__(self,db_config):
        self.db_config=db_config
        try:
            self.connection=psycopg2.connect(**db_config)
        except Exception as e:
            print("Error when connecting to the Database")
            print(f"{e}")
            

    def schema_detail(self,schema_name:Literal["public"]):
        schema_context="Tables:"
        try:
            connection=self.connection
            cursor=connection.cursor()

            cursor.execute("select table_name from information_schema.tables where table_schema=%s",(schema_name,))
            tables = cursor.fetchall()

            # Creating the Structured Schema of my tables to let LLM understand it properly
            for table in tables:
                schema_context+=f"\n Table Name: {table[0]}"
                cursor.execute("select column_name,data_type from information_schema.columns where table_name=%s",(table))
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

        except Exception as e:
            print(f"Error in Detecting the Tables and Schemas {e}")
            schema_context=f"Error in Detecting the Tables and Schemas {e}"
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

        return schema_context

    def execute_sql(self,query:str):
        try:
            connection = self.connection
            cursor = connection.cursor()
            cursor.execute(query)
            result = cursor.fetchall()
            connection.commit()
            return str(result)
        except Exception as e:
            print(f"Error executing query: {e}")
            return None
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

# config={
#     "host":"localhost",
#     "port":5433,
#     "database":"data_agent",
#     "user":"postgres",
#     "password":"12345678"
# }
# obj=DatabaseUtils(config)
# result=obj.schema_detail("public")

# with open("./test.txt","w") as file:
#     file.write(result)