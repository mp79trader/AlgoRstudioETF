
import sys
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(os.getcwd())

print("⏳ Importando módulos...")
try:
    from services.llamaETFPro import run_analysis, STRATEGIES
except ImportError as e:
    print(f"❌ Error importando servicios: {e}")
    sys.exit(1)

print(f"✅ Estrategias encontradas: {list(STRATEGIES.keys())}")
print("==================================================")
print("   TESTING ALL STRATEGIES IN TERMINAL")
print("==================================================")

for strategy_name in STRATEGIES.keys():
    print(f"\n\n🚀 >>> EJECUTANDO: {strategy_name}")
    print(f"    Perfil: {STRATEGIES[strategy_name]['name']}")
    print("-" * 40)
    
    try:
        # Run analysis
        # Note: This will print the internal logs of the strategy too
        strategy, returns, metrics = run_analysis(strategy_name)
        
        print(f"\n✅ [EXITO] {strategy_name} completada.")
        print("📊 Resumen de Métricas:")
        for k, v in metrics.items():
            print(f"  • {k}: {v}")
            
    except Exception as e:
        print(f"\n❌ [FALLO] Error en {strategy_name}: {e}")
        import traceback
        traceback.print_exc()

print("\n\n==================================================")
print("   TEST COMPLETO")
print("==================================================")
