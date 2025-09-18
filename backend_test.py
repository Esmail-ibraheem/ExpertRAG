import requests
import sys
import json
from datetime import datetime

class ExpertRAGAPITester:
    def __init__(self, base_url="https://query-gate.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0

    def run_test(self, name, method, endpoint, expected_status, data=None, timeout=30):
        """Run a single API test"""
        url = f"{self.api_url}/{endpoint}"
        headers = {'Content-Type': 'application/json'}

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, timeout=timeout)
            elif method == 'POST':
                response = requests.post(url, json=data, headers=headers, timeout=timeout)

            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ Passed - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    return True, response_data
                except:
                    return True, response.text
            else:
                print(f"❌ Failed - Expected {expected_status}, got {response.status_code}")
                print(f"   Response: {response.text[:200]}...")
                return False, {}

        except requests.exceptions.Timeout:
            print(f"❌ Failed - Request timed out after {timeout}s")
            return False, {}
        except Exception as e:
            print(f"❌ Failed - Error: {str(e)}")
            return False, {}

    def test_root_endpoint(self):
        """Test the root API endpoint"""
        return self.run_test("Root API Endpoint", "GET", "", 200)

    def test_system_stats(self):
        """Test system stats endpoint"""
        success, response = self.run_test("System Stats", "GET", "expertrag/stats", 200)
        
        if success:
            # Validate expected fields in stats
            required_fields = ['retriever', 'gating_threshold', 'system_config']
            for field in required_fields:
                if field not in response:
                    print(f"⚠️  Warning: Missing field '{field}' in stats response")
                    return False, response
            
            # Check retriever stats
            if 'retriever' in response:
                retriever = response['retriever']
                expected_retriever_fields = ['total_documents', 'model_name', 'embedding_dim']
                for field in expected_retriever_fields:
                    if field not in retriever:
                        print(f"⚠️  Warning: Missing retriever field '{field}'")
                        return False, response
                
                print(f"   📊 Documents indexed: {retriever.get('total_documents', 'N/A')}")
                print(f"   🤖 Embedding model: {retriever.get('model_name', 'N/A')}")
                print(f"   📏 Embedding dimension: {retriever.get('embedding_dim', 'N/A')}")
            
            if 'gating_threshold' in response:
                print(f"   🚪 Gating threshold: {response['gating_threshold']}")
        
        return success, response

    def test_demo_queries(self):
        """Test demo queries endpoint"""
        success, response = self.run_test("Demo Queries", "GET", "expertrag/demo-queries", 200)
        
        if success:
            if 'demo_queries' not in response:
                print("⚠️  Warning: Missing 'demo_queries' field in response")
                return False, response
            
            demo_queries = response['demo_queries']
            print(f"   📝 Found {len(demo_queries)} demo queries")
            
            # Validate demo query structure
            for i, query in enumerate(demo_queries):
                required_fields = ['query', 'description', 'expected_retrieval']
                for field in required_fields:
                    if field not in query:
                        print(f"⚠️  Warning: Demo query {i} missing field '{field}'")
                        return False, response
        
        return success, response

    def test_generation_simple_query(self):
        """Test generation with simple query (should skip retrieval)"""
        query_data = {
            "query": "Hi there",
            "retrieval": "auto",
            "top_k": 5,
            "fusion": "concat",
            "max_steps": 2
        }
        
        success, response = self.run_test(
            "Generation - Simple Query (Auto Mode)", 
            "POST", 
            "expertrag/generate", 
            200, 
            query_data,
            timeout=60
        )
        
        if success:
            # Validate response structure
            required_fields = ['answer', 'confidence', 'tokens', 'latency_ms', 'citations', 'retrieval_probability', 'used_retrieval']
            for field in required_fields:
                if field not in response:
                    print(f"⚠️  Warning: Missing field '{field}' in generation response")
                    return False, response
            
            print(f"   💬 Answer: {response.get('answer', 'N/A')[:100]}...")
            print(f"   🎯 Confidence: {response.get('confidence', 'N/A')}")
            print(f"   🔢 Tokens: {response.get('tokens', 'N/A')}")
            print(f"   ⏱️  Latency: {response.get('latency_ms', 'N/A')}ms")
            print(f"   📊 Retrieval probability: {response.get('retrieval_probability', 'N/A')}")
            print(f"   🔍 Used retrieval: {response.get('used_retrieval', 'N/A')}")
            print(f"   📚 Citations: {len(response.get('citations', []))}")
            
            # For simple query, retrieval probability should be low
            if response.get('retrieval_probability', 1.0) > 0.7:
                print("⚠️  Warning: Simple query has high retrieval probability")
        
        return success, response

    def test_generation_complex_query(self):
        """Test generation with complex query (should trigger retrieval)"""
        query_data = {
            "query": "What is artificial intelligence and how does it differ from machine learning?",
            "retrieval": "auto",
            "top_k": 5,
            "fusion": "concat",
            "max_steps": 2
        }
        
        success, response = self.run_test(
            "Generation - Complex Query (Auto Mode)", 
            "POST", 
            "expertrag/generate", 
            200, 
            query_data,
            timeout=60
        )
        
        if success:
            print(f"   💬 Answer: {response.get('answer', 'N/A')[:100]}...")
            print(f"   🎯 Confidence: {response.get('confidence', 'N/A')}")
            print(f"   📊 Retrieval probability: {response.get('retrieval_probability', 'N/A')}")
            print(f"   🔍 Used retrieval: {response.get('used_retrieval', 'N/A')}")
            print(f"   📚 Citations: {len(response.get('citations', []))}")
            
            # For complex query, retrieval probability should be high
            if response.get('retrieval_probability', 0.0) < 0.3:
                print("⚠️  Warning: Complex query has low retrieval probability")
        
        return success, response

    def test_generation_forced_retrieval(self):
        """Test generation with forced retrieval mode"""
        query_data = {
            "query": "Hi there",
            "retrieval": "on",
            "top_k": 5,
            "fusion": "concat",
            "max_steps": 2
        }
        
        success, response = self.run_test(
            "Generation - Forced Retrieval (On Mode)", 
            "POST", 
            "expertrag/generate", 
            200, 
            query_data,
            timeout=60
        )
        
        if success:
            print(f"   💬 Answer: {response.get('answer', 'N/A')[:100]}...")
            print(f"   🔍 Used retrieval: {response.get('used_retrieval', 'N/A')}")
            print(f"   📚 Citations: {len(response.get('citations', []))}")
            
            # With forced retrieval, should always use retrieval
            if not response.get('used_retrieval', False):
                print("⚠️  Warning: Forced retrieval mode did not use retrieval")
        
        return success, response

    def test_generation_no_retrieval(self):
        """Test generation with no retrieval mode"""
        query_data = {
            "query": "What is artificial intelligence?",
            "retrieval": "off",
            "top_k": 5,
            "fusion": "concat",
            "max_steps": 2
        }
        
        success, response = self.run_test(
            "Generation - No Retrieval (Off Mode)", 
            "POST", 
            "expertrag/generate", 
            200, 
            query_data,
            timeout=60
        )
        
        if success:
            print(f"   💬 Answer: {response.get('answer', 'N/A')[:100]}...")
            print(f"   🔍 Used retrieval: {response.get('used_retrieval', 'N/A')}")
            print(f"   📚 Citations: {len(response.get('citations', []))}")
            
            # With no retrieval mode, should never use retrieval
            if response.get('used_retrieval', True):
                print("⚠️  Warning: No retrieval mode used retrieval")
        
        return success, response

    def test_generation_augment_fusion(self):
        """Test generation with augment fusion mode"""
        query_data = {
            "query": "Explain machine learning",
            "retrieval": "on",
            "top_k": 3,
            "fusion": "augment",
            "max_steps": 1
        }
        
        success, response = self.run_test(
            "Generation - Augment Fusion Mode", 
            "POST", 
            "expertrag/generate", 
            200, 
            query_data,
            timeout=60
        )
        
        if success:
            print(f"   💬 Answer: {response.get('answer', 'N/A')[:100]}...")
            print(f"   🔍 Used retrieval: {response.get('used_retrieval', 'N/A')}")
            print(f"   📚 Citations: {len(response.get('citations', []))}")
        
        return success, response

    def test_invalid_generation_request(self):
        """Test generation with invalid request"""
        query_data = {
            "query": "",  # Empty query
            "retrieval": "invalid_mode",
            "top_k": -1,
            "fusion": "invalid_fusion"
        }
        
        success, response = self.run_test(
            "Generation - Invalid Request", 
            "POST", 
            "expertrag/generate", 
            422,  # Expecting validation error
            query_data
        )
        
        return success, response

def main():
    print("🚀 Starting ExpertRAG API Tests")
    print("=" * 50)
    
    tester = ExpertRAGAPITester()
    
    # Test basic endpoints
    tester.test_root_endpoint()
    tester.test_system_stats()
    tester.test_demo_queries()
    
    # Test generation with different modes and queries
    tester.test_generation_simple_query()
    tester.test_generation_complex_query()
    tester.test_generation_forced_retrieval()
    tester.test_generation_no_retrieval()
    tester.test_generation_augment_fusion()
    
    # Test error handling
    tester.test_invalid_generation_request()
    
    # Print final results
    print("\n" + "=" * 50)
    print(f"📊 Final Results: {tester.tests_passed}/{tester.tests_run} tests passed")
    
    if tester.tests_passed == tester.tests_run:
        print("🎉 All tests passed!")
        return 0
    else:
        print(f"❌ {tester.tests_run - tester.tests_passed} tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())