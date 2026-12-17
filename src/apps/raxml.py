from Bio import AlignIO
from pathlib import Path

EXTENSIONS = {
  ".fa": "fasta",
  ".fasta": "fasta",
  ".fna": "fasta",
  ".faa": "fasta",
  ".mafft": "fasta",
  ".phy": "phylip",
  ".phylip": "phylip",
}

def get_file_info(args, required_application_params):
  """
  Lê um arquivo de alinhamento de um dos tipos aceitos pelo RAxML, dos 
  possíveis cujas extensões são dados retorna o comprimento do 
  alinhamento e o número de sequências.

  Parameters:
      args (tuple): Tupla com os parâmetros da função de obter as 
      informações do alinhamento. Neste caso, somente precisamos do 
      caminho para o arquivo de  alinhamento.

  Retorna:
      dict: Um dicionário contendo o comprimento do alinhamento, na 
      chave 'Tamanho do alinhamento', e o número de sequências, na chave 
      'Numero de sequencias',  se nenhum erro ocorrer. Caso contrário,
      retorna None.
  """

  try:      
    # Como todas as variáveis da aplicação definidas pelo usuário estão
    # armazenadas no objeto da classe NameSpace
    # required_application_params então, como antes, a função getattr 
    # gerará uma exceção "KeyError" se args[0] não existir na tupla.
    # Neste caso, o valor retornado por getattr será o caminho completo
    # do arquivo para o qual desejamos obter as informações sobre o
    # alinhamento, passado pelo usuário. Geramos uma instância do objeto
    # Path para poder acessar o arquivo, e armazena a referência para
    # essa instância em file_path.
    file_path = Path(getattr(required_application_params, args[0]))

    # Descobre a extensão, para escolher o tipo correto do arquivo do
    # RAxML que foi passado pelo usuário.
    file_extension = file_path.suffix

    # Verifica se o tipo do arquivo é um dos aceitos pelo RAxML. Para
    # que o tipo do arquivo seja válido, a sua extensão deve ser uma das 
    # chaves do dicionário EXTENSIONS. Se for uma chave, a referência da
    # chave é o tipo do alinhamento. Em caso contrário,a função get do
    # dicionário retornará o valor default None, para indicar que o tipo
    # do arquivo é inválido.
    file_type = EXTENSIONS.get(file_extension, None)

    # Verifica se a extensão é valida, ou seja, diferente deo None.
    if file_type is not None:
      # Como o tipo do arquivo é válido, processa o arquivo com os 
      # alinhamentos usando a biblioteca Biopython.
      alignment = AlignIO.read(file_path, file_type)

      # Obtém o comprimento do alinhamento e o número de sequências.
      alignment_length = alignment.get_alignment_length()

      # Obtém o número de sequências no alinhamento.
      num_seqs = len(alignment)

      # Cria um dicionário com as informações do alinhamento, ou seja, o
      # comprimento do alinhamento, na chave 'Tamanho do alinhamento' e
      # o número de sequências, na chave 'Numero de sequencias'.
      info_alignment = {
        "Tamanho do alinhamento": alignment_length,
        "Numero de sequencias": num_seqs
      }

      # Retorna as informações sobre o arquivo de entrada do RAxML
      # com os alinhamentos.
      return info_alignment
    else:
      # Mostra uma mensagem informando ao usuário que o tipo do 
      # arquivo é desconhecido.
      print(f"❌ A extensão {file_extension} do arquivo {file_path} não é "
            "válida!")

      # Como o tipo é inválido, informamos o erro e retornamos None.
      return None

  # Trata exceções que podem ocorrer durante a leitura do arquivo de 
  # alinhamento e o seu processamento.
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
    print("❌ Erro desconhecido ao gerar as variáveis da aplicação RAxML!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, avise o erro ao administrador do sistema!")

    # Como ocorreu ume exceção, retornamos None para indicar que a
    # obtenção das variáveis da aplicação falhou.
    return None
