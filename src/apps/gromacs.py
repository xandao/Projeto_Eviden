import sys
import subprocess
import shlex
import math
from pathlib import Path

# Nome do executável do GROMACS.
GROMACS_EXEC = "gmx_mpi"

# Nome do módulo com o executável do GROMACS.
GROMACS_MODULE = "gromacs/2026.0_openmpi-4.1.4_cuda-12.6_sequana"

# Nome da chave com a variável categórica.
CHAVE_CATEGORIA = "coulombtype"

# Lista das possíveis categorias do campo categórico.
LISTA_CATEGORIAS = ["PME", "Cut-off", "Reaction-Field", "Ewald", 
                    "P3M-AD"]

def get_info_tpr_coded(args, required_application_params, str_mapeamento="XYZ", 
                       precisao=4):

  # Como todas as variáveis da aplicação definidas pelo usuário estão
  # armazenadas no objeto da classe NameSpace
  # required_application_params então, como antes, a função getattr
  # gerará uma exceção "KeyError" se args[0] não existir na tupla.
  # Neste caso, o valor retornado por getattr será o caminho completo
  # do arquivo para o qual desejamos obter as informações da simulação, 
  # passado pelo usuário. Geramos uma instância do objeto Path para
  # poder acessar o arquivo, e armazena a referência para essa instância
  # em file_path.
  tpr_filename = Path(getattr(required_application_params, args[0]))

  # Nome do arquivo com aspas, para considerar arquivos com espaços 
  # no caminho completo.
  tpr_quoted = shlex.quote(tpr_filename)

  # Expressão regular para achar os campos na saída do GROMACS.
  regex = (
      r"^[[:space:]]*(dt|rcoulomb|rvdw|fourierspacing|natoms|coulombtype)"
      r"[[:space:]]*=|^[[:space:]]*box\["
  )

  # Script para obter as informações não processadas do arquivo tpr 
  # tpr_filename usando o GROMACS. O uso do shlex é para lidar com
  # caminhos de arquivo com espaços.

  comando = (
      "\nset -eo pipefail\n"
      f"module load {GROMACS_MODULE}\n"
      f"{GROMACS_EXEC} dump -s {tpr_quoted} | grep -Ei '{regex}'\n"
      f"module unload {GROMACS_MODULE}\n"
  )

  try:
    # Arquivo no formato do pathlib (para obter somente o nome do 
    # arquivo e o tamanho dele.
    tpr_filename_path = Path(tpr_filename)

    # inicializa o dicionário com as informações do arquivo tpr com o
    # nome do arquivo e o seu tamanho.
    tpr_info = {}

    # Executa o comando para carregar o módulo.
    result = subprocess.run(["bash", "-lc", comando], capture_output=True, 
                            text=True, check=True)

    # Saída do script comando executado usando o bash.
    output = result.stdout
    # Separa as linhas do resultado.
    outputs = output.split("\n")

    # Lista para armazenar a matriz da caixa.
    matrix_caixa = []
    # Avalia cada linha do resultado
    for linha in outputs:
      # Se a linha for do tipo chave = valor.
      if "=" in linha:
        # Divide em dois campos, chave e valor, usando "=" como
        # separador.
        chave, valor = linha.split("=")
        # Remove os espaços iniciais e finais de chave, se existirem.
        chave = chave.strip()
        # Remove os espaços iniciais e finais de valor, se existirem.
        valor = valor.strip()
        # Verifica se a chave começa com box.
        if chave.startswith("box"):
          # Se a chave começar com "box", que tem, sem os espaços
          # adicionais, o formato box[numero]={valor1,valor2,valor3}. 
          # Para obter uma posição inteira, converte o número em
          # box[numero] e, para fazer isso, remove o "box[" e o "]" e
          # depois converte o "numero" para inteiro e o armazena em
          # posicao.
          posicao = int(chave.replace("box[", "").replace("]", ""))
          # Primeiramente removemos os espaços, o "{" e o "}" da lista 
          # de valores como strings.
          strvalores = valor.replace(" ", "").replace("{","").replace("}","")
          # Depois de removidos os espaços, o "{" e o "}", dividimos a 
          # lista de strings pela "," e convertemos os valores para float.  
          valores = [float(strvalor) for strvalor in strvalores.split(",")]
          # O valor de cada coordenada será a raiz da soma dos quadrados 
          # dos valores da linha da matriz (link do Gemini: 
          # https://share.google/aimode/JDBLnNkIkNQxzTK21).

          # Primeiramente inicializa o valor final com 0.
          valor_final = 0.0

          # Calcula a soma dos quadrados.
          for posaux in range(0, len(valores)):
            valor_final += valores[posaux] ** 2

          # Extrai a raiz quadrada da soma, para obter o valor final.
          valor_final = math.sqrt(valor_final)

          # Verifica se devemos calcular com x casas decimais.
          valor_final = round(valor_final, precisao)

          # Define o nome da chave e depois salva a coordenada da caixa.
          tpr_info[f"box {str_mapeamento[posicao]}"] = valor_final

          # Adiciona a linha atual na matriz da caixa.
          matrix_caixa.append(valores)
        else:
          # Como a chave não começa com box, então temos uma chave do 
          # dicionário chave e o valor valor. O tipo dependerá de ser 
          # possível fazer uma conversão de valor.
          try:
            # tentamos converter o valor para int.
            tpr_info[chave] = int(valor)
          except ValueError:
            try:
              # Como não foi possível converter para int, tentamos agora
              # para float.
              tpr_info[chave] = float(valor)
            except ValueError:
              # Verifica se a chave é a da categoria, para gerarmos as
              # codificações depois da categoria, pois a falha da
              # conversão do valor para int ou float indica que valor é
              # uma string.
              if chave == CHAVE_CATEGORIA:
                # Como a chave é da categoria, então codificamos a 
                # categoria dada por valor.
                for categoria in LISTA_CATEGORIAS:
                  # Verifica se o nome da categoria, dado em valor, é
                  # igual a categoria.
                  if categoria == valor:
                    tpr_info[f'{chave}-{categoria}'] = 1
                  else:
                    tpr_info[f'{chave}-{categoria}'] = 0 
              else:
                # Como não foi possível converter para int e float, e
                # como a chave não é a variável categórica 
                # CHAVE_CATEGORIA ("coulombtype") esperada, geramos uma
                # exceção informando sobre a variável categórica 
                # inesperada.
                raise TypeError("Foi encontrada uma variável categórica "
                                f"inesperada {chave} com o valor {valor}! "
                                "Deveria existir somente a variável "
                                f"categórica {CHAVE_CATEGORIA}!")

    # Retorna o dicionário com as variáveis de aplicação do GROMACS a 
    # serem usadas ao fazer as predições para escolher a melhor sugestão
    # de configuração.
    return tpr_info
  
  # Ocorreu um erro de tipo em alguma das conversões.
  except ValueError as e:
    print("❌ Valor inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro em valor alguma das conversões.
  except TypeError as e:
    print("❌ Tipo inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao acessar uma chave de um dicionario ou um campo de
  # um objeto. Este erro não deveria ocorrer, e indica um erro no código
  # do script de otimização ou no arquivo de configuração da aplicação
  # que o usuário está tentando otimizar.
  except KeyError as e:
    print(f"❌ Erro interno ao processar o valor da opção {e.args}.")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao executar um dos comandos do script bash
  # armazenado na string comando. 
  except subprocess.CalledProcessError as e:
    print(f"❌ Não foi possível executar o comando {e.cmd}!")
    print(f"❌ Código de saída: {e.returncode}")
    print(f"❌ mensagem de erro: {e.stderr}")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não foi encontrado.
  except FileNotFoundError as e:
    print(f"❌ O programa {e.filename} não foi achado no sistema!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O caminho é para um diretório e não um arquivo.
  except IsADirectoryError as e:
    print(f"❌ O caminho {e.filename} é um diretório!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não pôde ser aberto devido a problemas de permissão.
  except PermissionError as e:
    print("❌ O usuário não tem permissão para usar o programa "
          f"{e.filename} ou não tem permissão para criar arquivos "
          "temporários!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")
    
    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu um erro de I/O ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Não foi possível acessar o arquivo {e.filename}")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu alguma outra exceção inesperada.
  except Exception as e:
    print("❌ Erro desconhecido ao gerar as variáveis da aplicação GROMACS!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

def get_info_tpr_categorical(args, required_application_params, 
                             str_mapeamento="XYZ", precisao=4):

  # Como todas as variáveis da aplicação definidas pelo usuário estão
  # armazenadas no objeto da classe NameSpace
  # required_application_params então, como antes, a função getattr
  # gerará uma exceção "KeyError" se args[0] não existir na tupla.
  # Neste caso, o valor retornado por getattr será o caminho completo
  # do arquivo para o qual desejamos obter as informações da simulação, 
  # passado pelo usuário. Geramos uma instância do objeto Path para
  # poder acessar o arquivo, e armazena a referência para essa instância
  # em file_path.
  tpr_filename = Path(getattr(required_application_params, args[0]))

  # Nome do arquivo com aspas, para considerar arquivos com espaços 
  # no caminho completo.
  tpr_quoted = shlex.quote(tpr_filename)

  # Expressão regular para achar os campos na saída do GROMACS.
  regex = (
      r"^[[:space:]]*(dt|rcoulomb|rvdw|fourierspacing|natoms|coulombtype)"
      r"[[:space:]]*=|^[[:space:]]*box\["
  )

  # Script para obter as informações não processadas do arquivo tpr 
  # tpr_filename usando o GROMACS. O uso do shlex é para lidar com
  # caminhos de arquivo com espaços.

  comando = (
      "\nset -eo pipefail\n"
      f"module load {GROMACS_MODULE}\n"
      f"{GROMACS_EXEC} dump -s {tpr_quoted} | grep -Ei '{regex}'\n"
      f"module unload {GROMACS_MODULE}\n"
  )

  try:
    # Arquivo no formato do pathlib (para obter somente o nome do 
    # arquivo e o tamanho dele.
    tpr_filename_path = Path(tpr_filename)

    # inicializa o dicionário com as informações do arquivo tpr com o
    # nome do arquivo e o seu tamanho.
    tpr_info = {}

    # Executa o comando para carregar o módulo.
    result = subprocess.run(["bash", "-lc", comando], capture_output=True, 
                            text=True, check=True)

    # Saída do script comando executado usando o bash.
    output = result.stdout
    # Separa as linhas do resultado.
    outputs = output.split("\n")

    # Lista para armazenar a matriz da caixa.
    matrix_caixa = []
    # Avalia cada linha do resultado
    for linha in outputs:
      # Se a linha for do tipo chave = valor.
      if "=" in linha:
        # Divide em dois campos, chave e valor, usando "=" como
        # separador.
        chave, valor = linha.split("=")
        # Remove os espaços iniciais e finais de chave, se existirem.
        chave = chave.strip()
        # Remove os espaços iniciais e finais de valor, se existirem.
        valor = valor.strip()
        # Verifica se a chave começa com box.
        if chave.startswith("box"):
          # Se a chave começar com "box", que tem, sem os espaços
          # adicionais, o formato box[numero]={valor1,valor2,valor3}. 
          # Para obter uma posição inteira, converte o número em
          # box[numero] e, para fazer isso, remove o "box[" e o "]" e
          # depois converte o "numero" para inteiro e o armazena em
          # posicao.
          posicao = int(chave.replace("box[", "").replace("]", ""))
          # Primeiramente removemos os espaços, o "{" e o "}" da lista 
          # de valores como strings.
          strvalores = valor.replace(" ", "").replace("{","").replace("}","")
          # Depois de removidos os espaços, o "{" e o "}", dividimos a 
          # lista de strings pela "," e convertemos os valores para float.  
          valores = [float(strvalor) for strvalor in strvalores.split(",")]
          # O valor de cada coordenada será a raiz da soma dos quadrados 
          # dos valores da linha da matriz (link do Gemini: 
          # https://share.google/aimode/JDBLnNkIkNQxzTK21).

          # Primeiramente inicializa o valor final com 0.
          valor_final = 0.0

          # Calcula a soma dos quadrados.
          for posaux in range(0, len(valores)):
            valor_final += valores[posaux] ** 2

          # Extrai a raiz quadrada da soma, para obter o valor final.
          valor_final = math.sqrt(valor_final)

          # Verifica se devemos calcular com x casas decimais.
          valor_final = round(valor_final, precisao)

          # Define o nome da chave e depois salva a coordenada da caixa.
          tpr_info[f"box {str_mapeamento[posicao]}"] = valor_final

          # Adiciona a linha atual na matriz da caixa.
          matrix_caixa.append(valores)
        else:
          # Como a chave não começa com box, então temos uma chave do 
          # dicionário chave e o valor valor. O tipo dependerá de ser 
          # possível fazer uma conversão de valor.
          try:
            # tentamos converter o valor para int.
            tpr_info[chave] = int(valor)
          except ValueError:
            try:
              # Como não foi possível converter para int, tentamos agora
              # para float.
              tpr_info[chave] = float(valor)
            except ValueError:
              # Como não foi possível converter para int e float, 
              # então vamos supor que é uma string e armazenar valor 
              # no seu tipo original, se a chave, ou seja, a variável
              # categórica for CHAVE_CATEGORIA ("coulombtype"), pois não
              # deveria existir outras variáveis categóricas. 
              if chave == CHAVE_CATEGORIA:
                # Como a variável categórica é a CHAVE_CATEGORIA, então
                # retornamos o seu valor, que será codificada antes do
                # modelo ser treinado.
                tpr_info[chave] = valor
              else:
                # Como não foi possível converter para int e float, e
                # como a chave não é a variável categórica 
                # CHAVE_CATEGORIA ("coulombtype") esperada, geramos uma
                # exceção informando sobre a variável categórica 
                # inesperada.
                raise TypeError("Foi encontrada uma variável categórica "
                                f"inesperada {chave} com o valor {valor}! "
                                "Deveria existir somente a variável "
                                f"categórica {CHAVE_CATEGORIA}!")

    # Retorna o dicionário com as variáveis de aplicação do GROMACS a 
    # serem usadas ao fazer as predições para escolher a melhor sugestão
    # de configuração.
    return tpr_info
  
  # Ocorreu um erro de tipo em alguma das conversões.
  except ValueError as e:
    print("❌ Valor inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro em valor alguma das conversões.
  except TypeError as e:
    print("❌ Tipo inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao acessar uma chave de um dicionario ou um campo de
  # um objeto. Este erro não deveria ocorrer, e indica um erro no código
  # do script de otimização ou no arquivo de configuração da aplicação
  # que o usuário está tentando otimizar.
  except KeyError as e:
    print(f"❌ Erro interno ao processar o valor da opção {e.args}.")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao executar um dos comandos do script bash
  # armazenado na string comando. 
  except subprocess.CalledProcessError as e:
    print(f"❌ Não foi possível executar o comando {e.cmd}!")
    print(f"❌ Código de saída: {e.returncode}")
    print(f"❌ mensagem de erro: {e.stderr}")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não foi encontrado.
  except FileNotFoundError as e:
    print(f"❌ O programa {e.filename} não foi achado no sistema!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O caminho é para um diretório e não um arquivo.
  except IsADirectoryError as e:
    print(f"❌ O caminho {e.filename} é um diretório!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não pôde ser aberto devido a problemas de permissão.
  except PermissionError as e:
    print("❌ O usuário não tem permissão para usar o programa "
          f"{e.filename} ou não tem permissão para criar arquivos "
          "temporários!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")
    
    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu um erro de I/O ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Não foi possível acessar o arquivo {e.filename}")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu alguma outra exceção inesperada.
  except Exception as e:
    print("❌ Erro desconhecido ao gerar as variáveis da aplicação GROMACS!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None    

def get_info_tpr(args, required_application_params, str_mapeamento="XYZ", 
                 precisao=4):

  # Como todas as variáveis da aplicação definidas pelo usuário estão
  # armazenadas no objeto da classe NameSpace
  # required_application_params então, como antes, a função getattr
  # gerará uma exceção "KeyError" se args[0] não existir na tupla.
  # Neste caso, o valor retornado por getattr será o caminho completo
  # do arquivo para o qual desejamos obter as informações da simulação, 
  # passado pelo usuário. Geramos uma instância do objeto Path para
  # poder acessar o arquivo, e armazena a referência para essa instância
  # em file_path.
  tpr_filename = Path(getattr(required_application_params, args[0]))

  # Nome do arquivo com aspas, para considerar arquivos com espaços 
  # no caminho completo.
  tpr_quoted = shlex.quote(tpr_filename)

  # Expressão regular para achar os campos na saída do GROMACS.
  regex = (
      r"^[[:space:]]*(dt|rcoulomb|rvdw|fourierspacing|natoms)"
      r"[[:space:]]*=|^[[:space:]]*box\["
  )

  # Script para obter as informações não processadas do arquivo tpr 
  # tpr_filename usando o GROMACS. O uso do shlex é para lidar com
  # caminhos de arquivo com espaços.

  comando = (
      "\nset -eo pipefail\n"
      f"module load {GROMACS_MODULE}\n"
      f"{GROMACS_EXEC} dump -s {tpr_quoted} | grep -Ei '{regex}'\n"
      f"module unload {GROMACS_MODULE}\n"
  )

  try:
    # Arquivo no formato do pathlib (para obter somente o nome do 
    # arquivo e o tamanho dele.
    tpr_filename_path = Path(tpr_filename)

    # inicializa o dicionário com as informações do arquivo tpr com o
    # nome do arquivo e o seu tamanho.
    tpr_info = {}

    # Executa o comando para carregar o módulo.
    result = subprocess.run(["bash", "-lc", comando], capture_output=True, 
                            text=True, check=True)

    # Saída do script comando executado usando o bash.
    output = result.stdout
    # Separa as linhas do resultado.
    outputs = output.split("\n")

    # Lista para armazenar a matriz da caixa.
    matrix_caixa = []
    # Avalia cada linha do resultado
    for linha in outputs:
      # Se a linha for do tipo chave = valor.
      if "=" in linha:
        # Divide em dois campos, chave e valor, usando "=" como
        # separador.
        chave, valor = linha.split("=")
        # Remove os espaços iniciais e finais de chave, se existirem.
        chave = chave.strip()
        # Remove os espaços iniciais e finais de valor, se existirem.
        valor = valor.strip()
        # Verifica se a chave começa com box.
        if chave.startswith("box"):
          # Se a chave começar com "box", que tem, sem os espaços
          # adicionais, o formato box[numero]={valor1,valor2,valor3}. 
          # Para obter uma posição inteira, converte o número em
          # box[numero] e, para fazer isso, remove o "box[" e o "]" e
          # depois converte o "numero" para inteiro e o armazena em
          # posicao.
          posicao = int(chave.replace("box[", "").replace("]", ""))
          # Primeiramente removemos os espaços, o "{" e o "}" da lista 
          # de valores como strings.
          strvalores = valor.replace(" ", "").replace("{","").replace("}","")
          # Depois de removidos os espaços, o "{" e o "}", dividimos a 
          # lista de strings pela "," e convertemos os valores para float.  
          valores = [float(strvalor) for strvalor in strvalores.split(",")]
          # O valor de cada coordenada será a raiz da soma dos quadrados 
          # dos valores da linha da matriz (link do Gemini: 
          # https://share.google/aimode/JDBLnNkIkNQxzTK21).

          # Primeiramente inicializa o valor final com 0.
          valor_final = 0.0

          # Calcula a soma dos quadrados.
          for posaux in range(0, len(valores)):
            valor_final += valores[posaux] ** 2

          # Extrai a raiz quadrada da soma, para obter o valor final.
          valor_final = math.sqrt(valor_final)

          # Verifica se devemos calcular com x casas decimais.
          valor_final = round(valor_final, precisao)

          # Define o nome da chave e depois salva a coordenada da caixa.
          tpr_info[f"box {str_mapeamento[posicao]}"] = valor_final

          # Adiciona a linha atual na matriz da caixa.
          matrix_caixa.append(valores)
        else:
          # Como a chave não começa com box, então temos uma chave do 
          # dicionário chave e o valor valor. O tipo dependerá de ser 
          # possível fazer uma conversão de valor.
          try:
            # tentamos converter o valor para int.
            tpr_info[chave] = int(valor)
          except ValueError:
            try:
              # Como não foi possível converter para int, tentamos agora
              # para float.
              tpr_info[chave] = float(valor)
            except ValueError:
              # Na função de conversão geral, sem variáveis categóricas,
              # não podemos ter uma string, que seria um valor de uma
              # variável categórica por definição. Então, neste caso,
              # geramos uma exceção de TypeError.
              raise TypeError(f"Foi encontrada uma variável categórica "
                              f"inesperada {chave} com o valor {valor}!")

    # Retorna o dicionário com as variáveis de aplicação do GROMACS a 
    # serem usadas ao fazer as predições para escolher a melhor sugestão
    # de configuração.
    return tpr_info
  
  # Ocorreu um erro de tipo em alguma das conversões.
  except ValueError as e:
    print("❌ Valor inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro em valor alguma das conversões.
  except TypeError as e:
    print("❌ Tipo inválido usado ao converter as informações!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao acessar uma chave de um dicionario ou um campo de
  # um objeto. Este erro não deveria ocorrer, e indica um erro no código
  # do script de otimização ou no arquivo de configuração da aplicação
  # que o usuário está tentando otimizar.
  except KeyError as e:
    print(f"❌ Erro interno ao processar o valor da opção {e.args}.")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None

  # Ocorreu um erro ao executar um dos comandos do script bash
  # armazenado na string comando. 
  except subprocess.CalledProcessError as e:
    print(f"❌ Não foi possível executar o comando {e.cmd}!")
    print(f"❌ Código de saída: {e.returncode}")
    print(f"❌ mensagem de erro: {e.stderr}")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não foi encontrado.
  except FileNotFoundError as e:
    print(f"❌ O programa {e.filename} não foi achado no sistema!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O caminho é para um diretório e não um arquivo.
  except IsADirectoryError as e:
    print(f"❌ O caminho {e.filename} é um diretório!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # O arquivo não pôde ser aberto devido a problemas de permissão.
  except PermissionError as e:
    print("❌ O usuário não tem permissão para usar o programa "
          f"{e.filename} ou não tem permissão para criar arquivos "
          "temporários!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")
    
    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu um erro de I/O ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Não foi possível acessar o arquivo {e.filename}")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
  
  # Ocorreu alguma outra exceção inesperada.
  except Exception as e:
    print("❌ Erro desconhecido ao gerar as variáveis da aplicação GROMACS!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None    