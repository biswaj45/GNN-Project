"""
Test Neo4j connection
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from neo4j import GraphDatabase
from config.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

def test_connection():
    """Test Neo4j connection"""
    print("Testing Neo4j connection...")
    print(f"URI: {NEO4J_URI}")
    print(f"User: {NEO4J_USER}")
    print(f"Password: {'*' * len(NEO4J_PASSWORD)}")
    
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        
        # Verify connectivity
        with driver.session() as session:
            result = session.run("RETURN 'Connection successful!' AS message, datetime() AS timestamp")
            record = result.single()
            print(f"\n✓ {record['message']}")
            print(f"✓ Server time: {record['timestamp']}")
            
            # Get Neo4j version
            version_result = session.run("CALL dbms.components() YIELD name, versions RETURN name, versions[0] as version")
            for record in version_result:
                print(f"✓ {record['name']}: {record['version']}")
        
        driver.close()
        print("\n✓ Connection test PASSED!")
        return True
        
    except Exception as e:
        print(f"\n✗ Connection test FAILED!")
        print(f"Error: {str(e)}")
        print("\nPlease check:")
        print("1. Neo4j URI is correct (for Aura: neo4j+s://xxxxx.databases.neo4j.io)")
        print("2. Username is correct (usually 'neo4j')")
        print("3. Password is correct")
        print("4. Database is running and accessible")
        return False

if __name__ == "__main__":
    test_connection()
